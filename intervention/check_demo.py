import sys, h5py

def shapes(p):
    out = {}
    with h5py.File(p) as f:
        f.visititems(lambda n, o: out.__setitem__(n, o.shape) if isinstance(o, h5py.Dataset) else None)
    return out

a, b = shapes(sys.argv[1]), shapes(sys.argv[2])
print("only in normal demo:", sorted(set(a) - set(b)))
print("only in takeover demo:", sorted(set(b) - set(a)))
for k in sorted(set(a) & set(b)):
    print(k, a[k], b[k])