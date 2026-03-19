#Test if mps backend is working with torch
import torch

def test_mps():
    if torch.backends.mps.is_available():
        print("MPS backend is available.")
        # Create a tensor on the MPS device
        x = torch.tensor([1.0, 2.0, 3.0], device='mps')
        print("Tensor on MPS device:", x)
    else:
        print("MPS backend is not available.")

if __name__ == "__main__":
    test_mps()