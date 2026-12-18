
import torch
import ultralytics
import streamlit

print("===== ENVIRONMENT CHECK =====")

print("PyTorch:", torch.__version__)
print("Ultralytics:", ultralytics.__version__)
print("Streamlit:", streamlit.__version__)

print("\n===== GPU CHECK =====")

if torch.cuda.is_available():
    print("CUDA available: YES")
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2
        ),
        "GB"
    )
else:
    print("CUDA available: NO")
    print("Training will use CPU unless CUDA is configured.")

print("\nEnvironment check completed.")
