import torch
from lab_common import IN_CH, Net, device, train_x

model = Net(IN_CH).to(device)
with torch.autocast("cuda", dtype=torch.float16):
    out = model(train_x[:8])

print("Model weights dtype:", next(model.parameters()).dtype)
print("Output computation dtype:", out.dtype)
print("GPU:", torch.cuda.get_device_name(0))
