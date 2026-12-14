import torch
HID = 64
class DrexFeatures:
    def __init__(self):
        self.readout = torch.zeros(255, HID)
        self.temperature = 1.009
        self.gen = torch.Generator().manual_seed(0)
        self.calls = 0
    def with_img(self, state, question, images):
        self.calls += 1
        logits = torch.randn(255, generator=self.gen)
        probs = logits.softmax(0).tolist()
        h = torch.randn(360, HID, generator=self.gen) + 3.0       # a shared offset, as real hidden states have
        return probs, h, (15, 24)
