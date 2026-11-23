import json, numpy as np
import atari_A_build_p2 as P2

base = json.load(open('atari_A_w32_rounds.json', encoding='utf-8'))['final_params']

def cmp_cut(net, path):
    z = np.load(path); out = {}
    out['w1'] = float(np.max(np.abs(net['w1'] - z['w1'][:net['w1'].shape[0], :600])))
    out['b1'] = float(np.max(np.abs(net['b1'] - z['b1'][:net['b1'].shape[0]])))
    out['w2'] = float(np.max(np.abs(net['w2'] - z['w2'][:net['w2'].shape[0], :net['w2'].shape[1]])))
    out['b2'] = float(np.max(np.abs(net['b2'] - z['b2'][:net['b2'].shape[0]])))
    out['w3'] = float(np.max(np.abs(net['w3'] - z['w3'][:, :net['w3'].shape[1]])))
    out['b3'] = float(np.max(np.abs(net['b3'] - z['b3'])))
    rest = dict(
        w1=float(np.max(np.abs(z['w1'][32:, :]))),
        b1=float(np.max(np.abs(z['b1'][32:]))),
        w2=float(np.max(np.abs(z['w2'][32:, :]))),
        w2c=float(np.max(np.abs(z['w2'][:, 32:]))),
        b2=float(np.max(np.abs(z['b2'][32:]))),
        w3=float(np.max(np.abs(z['w3'][:, 32:]))))
    return out, {k: v for k, v in rest.items() if v != 0.0}

p51 = dict(base); p51.update(dict(k_s=16.0, lead_const=0.0, C_out=8.0))
net51, m51 = P2.build_p2(p51)
o, rest = cmp_cut(net51, 'atari_A_w128.npz')
print('r51 配置 vs atari_A_w128.npz（第50轮 w128）：前 32 行 max|diff| =', o)
print('   w128 第 33 行之后的非零项 =', rest if rest else '全零')

p100 = json.load(open('p2_final_params.json', encoding='utf-8'))['params']
net100, m100 = P2.build_p2(p100)
o2, rest2 = cmp_cut(net100, 'atari_A_w128_r100.npz')
print('r100 配置 vs atari_A_w128_r100.npz：前 32 行 max|diff| =', o2, '| 其余非零 =', rest2 if rest2 else '全零')
z = np.load('atari_A_w32_r100.npz')
print('r100 配置 vs atari_A_w32_r100.npz max|diff| =', {k: float(np.max(np.abs(net100[k]-z[k]))) for k in z.files})
