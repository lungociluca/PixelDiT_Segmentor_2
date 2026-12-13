"""Checks for MODEL.PIXELDIT.PROMPT.MODE "gt_classes" (PixelDiT conditioned on one
prompt per image naming the GT classes present), without the PixelDiT checkpoint,
the text encoder weights or detectron2 (tiny random PixelDiT, fake causal text
encoder, detectron2 / transformers stubbed). CPU or GPU.

Run from the repo root:  python tools/test_class_prompt.py
It checks:
  1. the prompt helpers: class names (main name, cleaned), class order (area /
     id / random), the template and repeated names;
  2. SAN.class_prompts: classes from the training instances (held-out classes left
     out) and from the GT map at evaluation (ignore label left out, "random" order
     falls back to "area"), the default prompt for an image without classes;
  3. SAN._encode_prompts (one batched call) = embed_condition per prompt;
  4. PixDiT_T2I with one prompt per image: every image of the batch gets exactly
     the features it gets alone with its own prompt, and a shared (1, L, D)
     prompt still broadcasts;
  5. SAN.run_diffusion_model with a condition (through DPMS and PixDiTTrainer):
     cond = None is the default prompt, the class prompt changes the features;
  6. the condition reaches every backbone pass: the side adapter's pass
     (_call_model, _call_model_shared) and the concept / mask-head pass
     (concept_pass).
"""
import importlib.abc
import importlib.machinery
import logging
import os
import sys
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
from torch import nn

# ----------------------------------------------------------------- import stubs
STUB_PREFIXES = ("detectron2", "open_clip", "pyrallis", "transformers", "pytz", "termcolor", "timm")


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in STUB_PREFIXES:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name)
        m.__path__ = []
        m.__spec__ = spec
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _StubFinder())
import detectron2.config  # noqa: E402
import detectron2.modeling  # noqa: E402

detectron2.config.configurable = lambda f: f
detectron2.modeling.META_ARCH_REGISTRY.register = lambda: (lambda cls: cls)


def _package(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m


# Load san/model/san.py without san/__init__.py (datasets, side adapter, ...).
_package("san", os.path.join(ROOT, "san"))
_package("san.model", os.path.join(ROOT, "san", "model"))
_package("san.utils", os.path.join(ROOT, "san", "utils"))
for name in ("san.model.criterion", "san.model.matcher", "san.model.side_adapter", "san.utils.amp"):
    sys.modules[name] = mock.MagicMock(name=name)
logger_mod = types.ModuleType("t2i.diffusion.utils.logger")
logger_mod.get_root_logger = lambda *a, **k: logging.getLogger("test")
sys.modules["t2i.diffusion.utils.logger"] = logger_mod

import t2i.config as local_config  # noqa: E402
from san.model.concept_classifier import (  # noqa: E402
    class_list_prompt,
    instruction_prefix,
    order_present_classes,
    prompt_class_name,
)
from san.model.san import SAN  # noqa: E402
from t2i.diffusion.model.trainer import PixDiTTrainer  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
local_config.device = device
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
D_TXT = 32


# ------------------------------------------------------------- fake text side
class _Tokens(dict):
    __getattr__ = dict.__getitem__

    def to(self, dev):
        return _Tokens({k: v.to(dev) for k, v in self.items()})


class FakeTokenizer:
    """Word-level tokenizer, BOS = 1, pad = 0, right padding."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, prompts, max_length=300, padding="max_length", truncation=True, return_tensors="pt"):
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = torch.zeros(len(prompts), max_length, dtype=torch.long)
        for i, p in enumerate(prompts):
            toks = [1] + [self.vocab.setdefault(w, len(self.vocab) + 2) for w in p.split()]
            toks = toks[:max_length]
            ids[i, : len(toks)] = torch.tensor(toks)
        return _Tokens(input_ids=ids, attention_mask=(ids > 0).long())


class FakeCausalEncoder(nn.Module):
    """Causal: state t = running mean of the embeddings of tokens 0..t (+ a
    nonlinearity), so right padding never changes the real tokens' states."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(4096, D_TXT)

    def forward(self, input_ids, attention_mask, **kw):
        e = self.emb(input_ids)
        n = torch.arange(1, e.shape[1] + 1, device=e.device)[None, :, None]
        return (torch.tanh(e.cumsum(1) / n) * 50.0,)


# ----------------------------------------------------------------- tiny model
def tiny_san(layer_count=4, txt_len=300):
    local_config.layer_count = layer_count
    model = PixDiTTrainer(
        caption_channels=D_TXT,
        model_max_length=txt_len,
        extra=dict(patch_size=16, num_groups=4, hidden_size=96, patch_depth=6, pixel_depth=1,
                   txt_embed_dim=D_TXT, txt_max_length=txt_len),
    ).to(device).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.05)
    model.requires_grad_(False)

    san = object.__new__(SAN)
    nn.Module.__init__(san)
    san.model = model
    san.tokenizer = FakeTokenizer()
    san.text_encoder = FakeCausalEncoder().to(device).eval().requires_grad_(False)
    san.backbone_dtype = torch.float32
    san.amp_dtype = None
    emb, mask, count = san.embed_condition([local_config.default_prompt])
    san.default_emb, san.default_emb_mask, san.default_tokens_count = emb.float(), mask, count[0]
    object.__setattr__(san, "_prompt_tokenizer", san.tokenizer)
    object.__setattr__(san, "_prompt_encoder", san.text_encoder)
    san.prompt_mode = "gt_classes"
    san.prompt_template = "A picture with {classes}."
    san.prompt_separator = ", "
    san.prompt_order = "area"
    san.prompt_context = instruction_prefix(local_config.default_prompt)
    san._prompt_truncation_warned = False
    labels = ["person", "sky-other-merged", "chest of drawers, chest, bureau", "grass-merged", "tree"]
    san.class_labels = {"ds": labels}
    san.prompt_names = {"ds": [prompt_class_name(l) for l in labels]}
    san.concept_train_vocab = {}
    san.mask_head_space = "text"
    san.mask_head_attn_output = "pre_proj"
    san.training = False
    return san


def check_helpers():
    assert prompt_class_name("sky-other-merged") == "sky"
    assert prompt_class_name("chest of drawers, chest, bureau, dresser") == "chest of drawers"
    assert prompt_class_name("diningtable") == "dining table"
    c, a = torch.tensor([7, 2, 5]), torch.tensor([10, 300, 10])
    assert order_present_classes(c, a, "area") == [2, 5, 7]  # ties by class id
    assert order_present_classes(c, a, "id") == [2, 5, 7]
    assert order_present_classes(torch.tensor([3, 1]), torch.tensor([1, 9]), "area") == [1, 3]
    assert sorted(order_present_classes(c, a, "random")) == [2, 5, 7]
    assert order_present_classes(torch.tensor([], dtype=torch.long), torch.tensor([]), "area") == []
    p = class_list_prompt(["person", "sky", "Person", "tree"], "A picture with {classes}.", ", ", "CTX ")
    assert p == "CTX A picture with person, sky, tree.", p
    try:
        class_list_prompt(["a"], "no placeholder")
        raise AssertionError("template without {classes} accepted")
    except ValueError:
        pass
    print("prompt helpers: ok")


class _Instances:
    def __init__(self, classes, masks):
        self.gt_classes, self.gt_masks = classes, masks


class _Images:
    def __init__(self, tensor, sizes):
        self.tensor, self.image_sizes = tensor, sizes


def check_class_prompts():
    san = tiny_san()
    ctx = san.prompt_context
    H = W = 8
    # Training: instances of the crop; class 1 (sky) covers most, 3 (grass) held out.
    masks = torch.zeros(3, H, W, dtype=torch.bool)
    masks[0, :2] = True          # person: 16 px
    masks[1, 2:] = True          # sky: 48 px
    masks[2, 0, 0] = True        # grass: 1 px
    train_in = [{"instances": _Instances(torch.tensor([0, 1, 3]), masks)},
                {"instances": _Instances(torch.tensor([], dtype=torch.long), torch.zeros(0, H, W))}]
    images = _Images(torch.zeros(2, 3, H, W), [(H, W), (H, W)])
    san.training = True
    p = san.class_prompts(train_in, images, "ds")
    assert p == [ctx + "A picture with sky, person, grass.", None], p
    keep = torch.tensor([0, 1, 2, 4], device=device)
    remap = torch.full((5,), -1, dtype=torch.long, device=device)
    remap[keep] = torch.arange(4, device=device)
    san.concept_train_vocab = {"ds": (keep, remap)}
    p = san.class_prompts(train_in, images, "ds")
    assert p == [ctx + "A picture with sky, person.", None], p
    # Evaluation: GT map; held-out classes are named (only training hides them);
    # ignore label 255 is no class; "random" falls back to "area".
    san.training = False
    san.prompt_order = "random"
    gt = torch.full((H, W), 255, dtype=torch.long)
    gt[:3] = 3                   # grass 24 px
    gt[3:5] = 2                  # chest of drawers 16 px
    gt[5, :1] = 4                # tree 1 px
    with mock.patch.object(SAN, "_ignore_label", staticmethod(lambda name: 255)):
        p = san.class_prompts([{"sem_seg": gt}], _Images(torch.zeros(1, 3, H, W), [(H, W)]), "ds")
    assert p == [ctx + "A picture with grass, chest of drawers, tree."], p
    print("class prompts (train instances, eval GT map, holdout, order): ok")


def check_encode_prompts():
    san = tiny_san()
    prompts = ["A picture with sky, person.", local_config.default_prompt, "x " * 400]
    emb, mask, count = san._encode_prompts(prompts)
    assert emb.shape == (3, 1, 300, D_TXT) and mask.shape == (3, 300) and emb.dtype == torch.float32
    for i, p in enumerate(prompts):
        e1, m1, c1 = san.embed_condition([p])
        assert torch.allclose(emb[i], e1[0].float(), atol=1e-5), i
        assert torch.equal(mask[i], m1[0]) and int(count[i]) == int(c1[0])
    assert san._prompt_truncation_warned  # the 400-word prompt was cut at 300
    print("batched prompt encoding = per-prompt embed_condition: ok")


def check_core_per_image_prompt():
    san = tiny_san()
    core = san.model.core
    x = torch.randn(2, 3, 64, 64, device=device)
    t = torch.full((2,), 0.4, device=device)
    y = torch.randn(2, 300, D_TXT, device=device) * 20
    with torch.no_grad():
        seg = {"feature_layers": [2, 4]}
        core(x, t, y, segment_data=seg)
        for i in range(2):
            ref = {"feature_layers": [2, 4]}
            core(x[i:i + 1], t[i:i + 1], y[i:i + 1], segment_data=ref)
            for k in (2, 4):
                err = (seg["features"][k][i] - ref["features"][k][0]).abs().max().item()
                assert err < 1e-4, (i, k, err)
        # Shared prompt still broadcasts.
        shared, ref = {"feature_layers": [4]}, {"feature_layers": [4]}
        core(x, t, y[:1], segment_data=shared)
        core(x, t, y[:1].expand(2, -1, -1), segment_data=ref)
        assert torch.allclose(shared["features"][4], ref["features"][4], atol=1e-5)
        try:
            core(torch.randn(3, 3, 64, 64, device=device), torch.full((3,), 0.4, device=device), y,
                 segment_data={"feature_layers": [1]})
            raise AssertionError("2 prompts for 3 images accepted")
        except ValueError:
            pass
    print("PixDiT_T2I per-image prompts: ok")


def check_run_diffusion_model():
    san = tiny_san()
    x = torch.randn(2, 3, 64, 64, device=device)
    texts = [local_config.default_prompt, san.prompt_context + "A picture with sky, person."]
    emb, mask, count = san._encode_prompts(texts)
    cond = {"emb": emb, "mask": mask, "tokens_count": count, "prompts": texts}
    with torch.no_grad():
        seg_c, seg_d = {"feature_layers": [3]}, {"feature_layers": [3]}
        san.run_diffusion_model(x, seg_c, timestep=0.4, cond=cond)
        san.run_diffusion_model(x, seg_d, timestep=0.4, cond=None)
    fc, fd = seg_c["features"][3], seg_d["features"][3]
    # Image 0 got the default prompt either way; image 1 its class prompt.
    assert (fc[0] - fd[0]).abs().max().item() < 1e-4
    assert (fc[1] - fd[1]).abs().max().item() > 1e-3
    try:
        san.run_diffusion_model(x[:1], {"feature_layers": [1]}, cond=cond)
        raise AssertionError("condition / batch mismatch accepted")
    except ValueError:
        pass
    print("run_diffusion_model with a per-image condition: ok")


class _FakeSideAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, image, feats):
        self.seen = {k: v.clone() for k, v in feats.items()}
        B = image.shape[0]
        return [torch.zeros(B, 2, 4, 4, device=image.device)], [torch.zeros(B, 2, 2, device=image.device)]


def check_condition_reaches_every_pass():
    san = tiny_san()
    san.side_adapter_network = _FakeSideAdapter()
    san.feature_layers = [2, 4]
    san.concept_enabled = False
    san.concept_timestep = 0.4
    san.concept_noise_seed = 0
    san.mask_head = san.image_adapter = san.concept_adapter = None
    san.mask_head_only = True
    san.mask_head_layers = [4]
    san.region_tokens = False
    san.concept_embs = {"ds": torch.zeros(5, D_TXT)}
    x = torch.randn(2, 3, 64, 64, device=device)
    texts = [san.prompt_context + "A picture with tree.", san.prompt_context + "A picture with sky, person."]
    emb, mask, count = san._encode_prompts(texts)
    cond = {"emb": emb, "mask": mask, "tokens_count": count, "prompts": texts}

    def side_feats(shared, c):
        san.shared_pass = shared
        with torch.no_grad():
            san._call_model(x, "ds", c)
        return san.side_adapter_network.seen[4]

    for shared in (False, True):
        fc, fd = side_feats(shared, cond), side_feats(shared, None)
        assert (fc - fd).abs().max().item() > 1e-3, shared
        # Per image, = the image alone with its own prompt (no noise: the fixed
        # evaluation noise is drawn for the whole batch).
        san.concept_timestep = 0.0
        fc = side_feats(shared, cond)
        one = {k: v[1:] for k, v in cond.items() if k != "prompts"}
        with torch.no_grad():
            san._call_model(x[1:], "ds", one)
        assert (san.side_adapter_network.seen[4][0] - fc[1]).abs().max().item() < 1e-4, shared
        san.concept_timestep = 0.4
    with torch.no_grad():
        oc = san.concept_pass(x, "ds", cond=cond)["features"][4]
        od = san.concept_pass(x, "ds")["features"][4]
    assert (oc - od).abs().max().item() > 1e-3
    print("condition reaches the side adapter pass, the shared pass and the concept pass: ok")


if __name__ == "__main__":
    check_helpers()
    check_class_prompts()
    check_encode_prompts()
    check_core_per_image_prompt()
    check_run_diffusion_model()
    check_condition_reaches_every_pass()
    print("all class-prompt checks passed")
