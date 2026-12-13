"""Train an auxiliary classifier on real Train and select its checkpoint on Val."""
from train_classifier import main

if __name__ == "__main__":
    main(auxiliary=True)
