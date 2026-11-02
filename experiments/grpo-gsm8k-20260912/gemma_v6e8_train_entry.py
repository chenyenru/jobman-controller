"""Single-host v6e-8 CPU-Adam smoke with strict vLLM layout/parity gates."""
from gemma_v6e32_train_entry import main

if __name__ == "__main__":
    main(devices=8)
