"""Stage2 student for the mix line (mode1, k=1 explicit on the main track).

Same model/loss family as LatentSFTStage2SoftEmbedding, plus the user's design point: the student
carries the stage1 RoutedLMHead. Experts (k=2, k=3) are initialised from the stage1 union
routed_head.pt and trained jointly with the body LoRA. The position that predicts latent j is
projected with the expert of the ground-truth k_j (teacher-forced layout); explicit think tokens,
</think> and the answer use the bare head (k=1 == bare). The gate that picks k at inference is
deferred to RL; evaluation uses a fixed k policy (see one_example_generate_hf_routed).
"""
import json
import os

import torch
import torch.nn.functional as F
import torch.distributed as dist

from .modeling_stage2 import (
    LatentSFTStage2SoftEmbedding,
    LatentOutput,
    kd_kl_loss_topk,
    weighted_embedding_from_topk,
)
from .routed_head import RoutedLMHead


def _embed_tokens(latent_model):
    m = latent_model
    for _ in range(4):
        if hasattr(m, "embed_tokens"):
            return m.embed_tokens
        m = getattr(m, "model", None)
        if m is None:
            break
    raise AttributeError("embed_tokens not found")


def _lm_head(latent_model):
    # Qwen2.5-Math-7B 是 untied(tie_word_embeddings=False):输出头是 lm_head,
    # 不是 embed_tokens。routed_head 的 base 必须是 lm_head,否则和 stage1 存下的
    # routed_head.pt 对不上,forward 里的 hidden_states->lm_head 自检也会直接 assert 失败。
    m = latent_model
    for _ in range(4):
        if hasattr(m, "lm_head"):
            return m.lm_head
        m = getattr(m, "model", None)
        if m is None:
            break
    raise AttributeError("lm_head not found")


class GateHead(torch.nn.Module):
    """k-gate: hidden state at a segment boundary -> logits over the k classes (1 + expert ks).

    Trained in stage2 with CE against the teacher's (oracle, content-dependent) k for the next
    segment; at inference argmax/sampling picks k: k=1 -> explicit token, k>=2 -> expert-k latent.
    """

    def __init__(self, hidden, classes=(1, 2, 3), gate_hidden=512, dtype=torch.bfloat16):
        super().__init__()
        self.classes = tuple(int(c) for c in classes)
        self.class_of = {c: i for i, c in enumerate(self.classes)}
        self.net = torch.nn.Sequential(
            torch.nn.Linear(hidden, gate_hidden, dtype=dtype),
            torch.nn.GELU(),
            torch.nn.Linear(gate_hidden, len(self.classes), dtype=dtype),
        )

    def forward(self, h):
        return self.net(h.to(self.net[0].weight.dtype))

    def labels_from_k(self, ks, device):
        return torch.tensor([self.class_of[int(k)] for k in ks], dtype=torch.long, device=device)

    def k_from_logits(self, logits, sample=False, temperature=1.0):
        if sample:
            idx = torch.multinomial(torch.softmax(logits.float() / temperature, dim=-1), 1).squeeze(-1)
        else:
            idx = logits.argmax(dim=-1)
        return [self.classes[int(i)] for i in idx.reshape(-1).tolist()]


class LatentSFTStage2SoftEmbeddingMix(LatentSFTStage2SoftEmbedding):
    def __init__(self, *args, routed_head_path=None, expert_ks=(2, 3), routed_head_trainable=True,
                 lora_rank=32, gate_w=0.0, gate_hidden=512, gate_head_path=None, gate_ks=None,
                 gate_detach=False, **kwargs):
        super().__init__(*args, lora_rank=lora_rank, **kwargs)
        self.expert_ks = tuple(int(k) for k in expert_ks)
        self.routed_head_trainable = routed_head_trainable
        base_w = _lm_head(self.latent_model).weight  # 输出头:untied 模型必须用 lm_head
        self.gate_w = float(gate_w)
        # gate_detach: gate CE 只训 gate 头, 不回传进主干(隐状态 detach)
        self.gate_detach = bool(gate_detach)
        self.gate_head = None
        if self.gate_w > 0 or gate_head_path is not None:
            # 类别必须是 1,2,... 连续: sglang 采样器按 argmax+1 取 k
            classes = tuple(int(k) for k in gate_ks) if gate_ks else (1,) + self.expert_ks
            assert classes == tuple(range(1, len(classes) + 1)), f"gate classes must be 1..n, got {classes}"
            self.gate_head = GateHead(base_w.shape[1], classes=classes, gate_hidden=gate_hidden,
                                      dtype=base_w.dtype)
            if gate_head_path is not None:
                self.gate_head.load_state_dict(torch.load(gate_head_path, map_location="cpu", weights_only=True))
            self.gate_head.requires_grad_(True)
            print(f"[gate] classes={self.gate_head.classes} hidden={gate_hidden} gate_w={self.gate_w} detach={self.gate_detach} "
                  f"init={'fresh' if gate_head_path is None else gate_head_path}", flush=True)
        self.routed_lm_head = RoutedLMHead(base_w, expert_ks=self.expert_ks, r=lora_rank, alpha=lora_rank * 2)
        if routed_head_path is not None:
            sd = torch.load(routed_head_path, map_location="cpu", weights_only=True)
            missing, unexpected = self.routed_lm_head.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected keys in routed head ckpt: {unexpected}"
            src = routed_head_path
        else:
            src = "fresh init (B=0)"
        self.routed_lm_head.requires_grad_(bool(routed_head_trainable))
        n = sum(p.numel() for p in self.routed_lm_head.parameters())
        print(f"[routed_head] STAGE2 student head: experts={self.expert_ks} params={n / 1e6:.2f}M "
              f"trainable={routed_head_trainable} init={src}", flush=True)

    def save(self, output_dir: str):
        super().save(output_dir)
        # the parent __init__ saves base_model before the routed head exists -> guard
        if getattr(self, "routed_lm_head", None) is not None:
            torch.save(self.routed_lm_head.state_dict(), os.path.join(output_dir, "routed_head.pt"))
        if getattr(self, "gate_head", None) is not None:
            torch.save(self.gate_head.state_dict(), os.path.join(output_dir, "gate_head.pt"))

    def forward(self, input_ids=None, attention_mask=None, latent_pos=None, latent_probs=None,
                latent_indices=None, latent_ks=None, labels=None, gate_pos=None, gate_k=None, **kwargs):
        bs = input_ids.shape[0]
        decoder_mask = input_ids == -100
        ids_for_embed = input_ids.masked_fill(decoder_mask, self.tokenizer.pad_token_id)
        W = _embed_tokens(self.latent_model)
        input_embeddings = W(ids_for_embed).detach()

        rows = []
        for b in range(bs):
            pos = latent_pos[b]
            row = input_embeddings[b]
            if len(pos) > 0:
                x = weighted_embedding_from_topk(latent_probs[b], latent_indices[b], W)
                x = x.to(device=row.device, dtype=row.dtype)
                pos_t = torch.as_tensor(pos, dtype=torch.long, device=row.device)
                assert bool(decoder_mask[b, pos_t].all()), f"latent_pos not on -100 slots (row {b})"
                row = row.clone()
                row[pos_t] = x
            rows.append(row)
        input_embeddings = torch.stack(rows, dim=0)

        out = self.latent_model(inputs_embeds=input_embeddings, attention_mask=attention_mask,
                                output_hidden_states=True)
        logits = out.logits
        h_last = out.hidden_states[-1]  # post final-norm hidden states, the lm_head input
        if not getattr(self, "_hs_checked", False):
            # one-time check: hidden_states[-1] must be exactly what lm_head consumed
            ref = F.linear(h_last[0, :8].to(self.routed_lm_head.weight.dtype), self.routed_lm_head.weight).float()
            diff = (ref - logits[0, :8].float()).abs().max().item()
            print(f"[routed_head] hidden_states[-1] -> lm_head consistency: max|diff|={diff:.4f}", flush=True)
            assert diff < 0.5, "hidden_states[-1] is not the lm_head input (norm mismatch)"
            self._hs_checked = True

        # CE (shift) on explicit think tokens + </think> + answer; latent slots are -100 in labels,
        # so the rows that predict latents never enter the CE.
        shift_logits = logits[..., :-1, :].contiguous().view(-1, self.latent_model.config.vocab_size)
        shift_labels = labels[..., 1:].contiguous().view(-1).to(shift_logits.device)
        loss_ce = self.loss_ce(shift_logits, shift_labels)

        # KL on the rows that predict each latent, projected with the expert of the ground-truth k.
        loss_kl = torch.tensor(0., device=logits.device, dtype=logits.dtype)
        n_lat = 0
        for b in range(bs):
            pos = latent_pos[b]
            if len(pos) == 0:
                continue
            pos_t = torch.as_tensor(pos, dtype=torch.long, device=logits.device)
            assert int(pos_t.min()) >= 1
            k_t = torch.as_tensor(latent_ks[b], dtype=torch.long, device=logits.device)
            assert k_t.numel() == pos_t.numel()
            h_sel = h_last[b, pos_t - 1].to(dtype=self.routed_lm_head.weight.dtype)
            p_logits = self.routed_lm_head(h_sel, k_t)  # base + expert(k) delta
            t_idx = latent_indices[b].to(device=logits.device, dtype=torch.long)
            t_prb = latent_probs[b].to(device=logits.device, dtype=p_logits.dtype)
            loss_kl = loss_kl + kd_kl_loss_topk(p_logits, t_prb, t_idx)
            n_lat += len(pos)
        loss_kl = loss_kl / bs
        loss = self.ce_w * loss_ce + self.kl_w * loss_kl

        # gate CE: at every segment boundary the hidden state predicts the teacher's k for the next segment
        loss_gate = torch.tensor(0., device=logits.device)
        n_gate = n_gate_ok = 0
        _gstat = {}
        if self.gate_head is not None and self.gate_w > 0 and gate_pos is not None:
            hs, ys = [], []
            for b in range(bs):
                if len(gate_pos[b]) == 0:
                    continue
                gp = torch.as_tensor(gate_pos[b], dtype=torch.long, device=logits.device)
                hs.append(h_last[b, gp]); ys.append(self.gate_head.labels_from_k(gate_k[b], logits.device))
            if hs:
                hcat = torch.cat(hs, dim=0); ycat = torch.cat(ys, dim=0)
                if self.gate_detach:
                    hcat = hcat.detach()
                g_logits = self.gate_head(hcat).float()
                loss_gate = F.cross_entropy(g_logits, ycat)
                n_gate = int(ycat.numel()); n_gate_ok = int((g_logits.argmax(-1) == ycat).sum())
                _gpred = g_logits.argmax(-1)
                _gstat = {f"gate_rec_k{c}": (float(((_gpred == i) & (ycat == i)).sum()) / max(int((ycat == i).sum()), 1))
                          for i, c in enumerate(self.gate_head.classes)}
                _gstat["gate_frac_k1"] = float((ycat == 0).float().mean())
                loss = loss + self.gate_w * loss_gate.to(loss.dtype)

        # CE 按区域拆开记: mid = </think> 之前的 k=1 显式 think token, tag = </think>, ans = 答案(含 eos);
        # post = tag + ans, 与 repro stage2 的 CE 同口径(repro 只在 </think> 和答案上算 CE)。只记录, 不参与梯度。
        _ce = {}
        with torch.no_grad():
            _tc = [int(x) for x in self.latent_token_ids[1]]
            # 只在有标签的行上转 float 算 CE(数值与整张算相同); 整张 .float() 会多占 ~9GB, 长行时 OOM
            _sel = (shift_labels != -100).nonzero(as_tuple=True)[0]
            _per = torch.zeros(shift_labels.shape[0], dtype=torch.float32, device=shift_logits.device)
            if _sel.numel():
                _per[_sel] = F.cross_entropy(shift_logits[_sel].float(), shift_labels[_sel], reduction="none")
            _per = _per.view(bs, -1)
            _valid = labels[..., 1:].to(_per.device) != -100
            _p = torch.arange(_per.shape[1], device=_per.device).unsqueeze(0) + 1
            _ts = torch.full((bs, 1), 10 ** 9, dtype=torch.long, device=_per.device)
            for b in range(bs):
                ids = input_ids[b].tolist()
                for j in range(len(ids) - len(_tc), -1, -1):
                    if ids[j:j + len(_tc)] == _tc:
                        _ts[b, 0] = j; break
            for name, m in (("mid", _valid & (_p < _ts)), ("tag", _valid & (_p >= _ts) & (_p < _ts + len(_tc))),
                            ("ans", _valid & (_p >= _ts + len(_tc))), ("post", _valid & (_p >= _ts))):
                c = int(m.sum()); _ce["n_" + name] = c
                _ce["ce_" + name] = float(_per[m].sum() / c) if c else None
        if dist.is_initialized() and dist.get_rank() == 0 and self.save_path is not None:
            with open(os.path.join(self.save_path, "loss.jsonl"), "a") as f:
                f.write(json.dumps({"loss": loss.item(), "loss_ce": loss_ce.item(),
                                    "loss_kl": loss_kl.item(), "n_latent": n_lat,
                                    "loss_gate": float(loss_gate.item()), "gate_acc": (n_gate_ok / n_gate) if n_gate else None, **_gstat, **_ce}) + "\n")
        return LatentOutput(loss=loss, logits=logits)

    @staticmethod
    def one_example_generate_hf_routed(model, inputs, max_new_tokens=50, temperature=1.0, top_p=0.9,
                                       do_sample=True, topk_interpolation=10, k_policy="bare",
                                       dice_ks=(1, 2, 3), dice_weights=(1.0, 2.0, 2.0)):
        """Think-region generation with the student's routed head.

        k_policy:
          'dice' : at every step draw k from dice_ks with dice_weights (the training dice, 1:2:2).
                   k>=2 -> expert-k projection, top-K soft mixture fed back  (a latent)
                   k==1 -> bare head, greedy token fed back as a hard embedding (explicit CoT)
          'bare' : every step a latent through the bare head (no expert)
          '2'/'3': every step a latent through that expert
          'gate' : the trained GateHead (model.gate_head) picks k from the current hidden state
                   (argmax; 'gate_sample' samples it)
        The </think> stop check always uses the bare-head argmax (the head that predicted </think>
        in training). Returns counts of latent and explicit steps.
        """
        import random as _random
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        routed = model.routed_lm_head
        gate = getattr(model, "gate_head", None)
        embed = _embed_tokens(model)
        W = embed.weight.detach()
        stop_id = model.latent_token_ids[1][0]

        generated_ids, think_states, past = [], [], None
        n_lat = n_exp = 0
        k_hist = {}
        with torch.no_grad():
            input_embeddings = embed(input_ids)
            for _ in range(max_new_tokens):
                out = model(inputs_embeds=input_embeddings, attention_mask=attention_mask,
                            past_key_values=past, use_cache=True, output_hidden_states=True)
                past = out.past_key_values
                bare_logits = out.logits[:, -1, :]
                next_token = torch.argmax(bare_logits, dim=-1, keepdim=True)
                if next_token[0, 0].item() == stop_id:
                    break
                if k_policy.startswith("dice"):   # "dice", "dice12", ... weights decide which ks can appear
                    k = _random.choices(list(dice_ks), weights=list(dice_weights))[0]
                elif k_policy.startswith("gate"):
                    assert gate is not None, "k_policy=gate needs model.gate_head"
                    h_g = out.hidden_states[-1][:, -1, :]
                    k = gate.k_from_logits(gate(h_g), sample=(k_policy == "gate_sample"))[0]
                    k_hist[k] = k_hist.get(k, 0) + 1
                elif k_policy == "bare":
                    k = 0   # latent through the bare head
                else:
                    k = int(k_policy)
                if k == 1:
                    # explicit CoT token: greedy from the bare head, fed back as its own embedding
                    emb = embed(next_token)                          # [1,1,h]
                    n_exp += 1
                else:
                    h = out.hidden_states[-1][:, -1, :].to(dtype=routed.weight.dtype)
                    if k == 0:
                        lat_logits = bare_logits
                    else:
                        lat_logits = routed(h, torch.full((h.shape[0],), k, dtype=torch.long, device=h.device))
                    topk_logits, topk_indices = torch.topk(lat_logits, k=topk_interpolation, dim=-1)
                    topk_probs = torch.softmax(topk_logits.float(), dim=-1).to(W.dtype)
                    emb = (F.embedding(topk_indices, W) * topk_probs.unsqueeze(-1)).sum(dim=1).unsqueeze(1)
                    n_lat += 1
                generated_ids.append(int(next_token.item()))
                think_states.append(emb)
                input_embeddings = emb
                attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.size(0), 1), device=attention_mask.device)], dim=1)

            prompt_emb = embed(inputs["input_ids"])
            think_ids = torch.LongTensor(model.latent_token_ids[1]).unsqueeze(0).to(model.device)
            think_end_emb = embed(think_ids)
            parts = [prompt_emb] + ([torch.cat(think_states, dim=1)] if think_states else []) + [think_end_emb]
            full_emb = torch.cat(parts, dim=1)
            attn = torch.ones((1, full_emb.shape[1]), dtype=torch.long, device=model.device)
            gen = model.generate(inputs_embeds=full_emb, attention_mask=attn, max_new_tokens=max_new_tokens,
                                 do_sample=do_sample, temperature=temperature, top_p=top_p)
            think_txt = model.tokenizer.decode(generated_ids, skip_special_tokens=False) if generated_ids else ""
            text = think_txt + model.tokenizer.decode(gen[0], skip_special_tokens=False)
        return {"text": text, "stopped_early": False, "generate_token_num": n_lat + n_exp,
                "n_latent": n_lat, "n_explicit": n_exp, "k_hist": k_hist}
