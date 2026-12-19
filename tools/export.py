"""Export Lotus-D Normal (one step) to a single ONNX graph with fp16 weights and fp32 input/output."""
import sys, torch, onnx
from diffusers import UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer

M, OUT = sys.argv[1], sys.argv[2]
f32 = torch.float32
tok = CLIPTokenizer.from_pretrained(M, subfolder="tokenizer")
te = CLIPTextModel.from_pretrained(M, subfolder="text_encoder", torch_dtype=f32)
ids = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
with torch.no_grad():
    emb = te(ids)[0].float()
del te
unet = UNet2DConditionModel.from_pretrained(M, subfolder="unet", torch_dtype=f32).eval()
vae = AutoencoderKL.from_pretrained(M, subfolder="vae", torch_dtype=f32).eval()
sf = vae.config.scaling_factor
t = torch.tensor([[1.0, 0.0]])
task = torch.cat([torch.sin(t), torch.cos(t)], -1)


class Lotus(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.unet, s.vae = unet, vae
        s.register_buffer("emb", emb)
        s.register_buffer("task", task)
        s.register_buffer("t", torch.tensor([999]))

    def forward(s, image):  # 1x3xHxW, 0..1
        x = image * 2 - 1
        m = s.vae.quant_conv(s.vae.encoder(x))
        lat = m[:, :4] * sf  # mean of the latent distribution (deterministic)
        p = s.unet(lat, s.t, encoder_hidden_states=s.emb, class_labels=s.task, return_dict=False)[0]
        return s.vae.decode(p / sf, return_dict=False)[0].clamp(-1, 1)


class Half(torch.nn.Module):
    def __init__(s, m):
        super().__init__()
        s.m = m

    def forward(s, image):
        return s.m(image.half()).float()


mod = Half(Lotus().eval().half()).eval()
x = torch.rand(1, 3, 256, 320)
torch.onnx.export(mod, (x,), "tmp/model.onnx", input_names=["image"], output_names=["normal"], opset_version=17,
                  dynamic_axes={"image": {2: "h", 3: "w"}, "normal": {2: "h", 3: "w"}}, dynamo=False, external_data=True)
onnx.save(onnx.load("tmp/model.onnx"), OUT)
print("exported", OUT)
