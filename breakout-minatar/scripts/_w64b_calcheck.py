import importlib.util, sys, numpy as np
spec = importlib.util.spec_from_file_location("w64b_build", "w64b_build.py")
b = importlib.util.module_from_spec(spec); sys.modules["w64b_build"]=b; spec.loader.exec_module(b)
enc = b.load_enc()
def probe(q, pad, r,c,tr,tc):
    net = b.build(q)
    x = enc.flatten(enc.encode(b.make_state(r,c,tr,tc,pad))).astype(np.float64)
    lg,_,_ = b.forward(net, x)
    p = np.exp(lg-lg.max()); p/=p.sum()
    return float(lg[3]-lg[1]), int(np.argmax(lg)), [round(float(v),4) for v in p]
for name, over in (("P0", {}), ("dz=0.5", dict(dz=0.5)), ("dz=2.0", dict(dz=2.0)),
                   ("dzpos2/dzneg1", dict(dz_pos=2.0, dz_neg=1.0)),
                   ("t_off=1", dict(t_off=1.0)), ("align=0.5", dict(align_nudge=0.5)),
                   ("bb=1.0", dict(bottom_boost=1.0))):
    q,c,net = b.resolve({**dict(b.P0), **over}, enc)
    d0p, a0p, p0p = probe(q, 4, 8,4,7,3)     # d=0, s=+1
    d0m, a0m, p0m = probe(q, 5, 8,5,7,6)     # d=0, s=-1
    d3, a3, p3 = probe(q, 7, 8,4,7,3)        # d=+3
    print("%-14s beta=%9.4f | d0(+1)=%9.3f arg=%d p=%s | d0(-1)=%9.3f arg=%d | d=+3 %9.3f arg=%d"
          % (name, q["beta0"], d0p, a0p, p0p, d0m, a0m, d3, a3))
