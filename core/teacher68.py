import torch,sys,types,importlib.util
from crossreg.runtime import load_refiner,ROOT
from outdoor_registration.model import GeoTransformer as Forward
def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def start():
    torch.cuda.set_per_process_memory_fraction(0.22)
    folder = ROOT / "indoor_frontend"
    cfg = module("indoor_config", folder / "config.py").make_cfg()
    sys.path.insert(0, str(folder))
    original = module("indoor_model", folder / "model.py")
    m = original.create_model(cfg).cuda().eval()
    state = torch.load(
        ROOT / "weights" / "geotransformer-3dmatch.pth.tar", map_location="cpu", weights_only=False
    )
    m.load_state_dict(state["model"], strict=True)
    m.forward = types.MethodType(Forward.forward, m)
    return m, cfg, [38, 36, 36, 38], load_refiner()


def forward(m, v):
    logits = []
    hook = m.optimal_transport.register_forward_pre_hook(
        lambda mod, args: logits.append(args[0])
    )
    m.fine_matching.acceptance_radius = 0.1
    try:
        raw = m(v)
    finally:
        hook.remove()
    raw["interaction_logits"] = logits[0]
    for k in list(raw):
        if "points" in k:
            raw[k] = raw[k] * 12.0
    t = raw["estimated_transform"].clone().double()
    t[:3, 3] *= 12.0
    raw["estimated_transform"] = t.float()
    m.fine_matching.acceptance_radius = 1.2
    return raw
