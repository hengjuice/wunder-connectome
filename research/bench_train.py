import time, torch
torch.set_num_threads(8)
for H, B, T in [(128, 32, 512), (128, 64, 512), (256, 64, 512)]:
    m = torch.nn.GRU(112, H, num_layers=2, batch_first=True)
    head = torch.nn.Linear(H, 2)
    opt = torch.optim.Adam(list(m.parameters()) + list(head.parameters()), 1e-3)
    x = torch.randn(B, T, 112); y = torch.randn(B, T, 2)
    for i in range(4):
        if i == 1: t = time.perf_counter()
        out, _ = m(x); loss = ((head(out) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    dt = (time.perf_counter() - t) / 3
    print(f"H={H} B={B} T={T}: {B*T/dt/1e3:.0f}k steps/s -> epoch over 212M rows {212e6/(B*T/dt)/3600:.1f} h")
