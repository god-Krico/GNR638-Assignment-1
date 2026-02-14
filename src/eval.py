import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("test_dataset_dir", help="Parent directory of hidden test dataset (image-folder format)")
    p.add_argument("weights_path", help="Path to saved weights from training")
    args = p.parse_args()

    print("EVAL invoked")
    print("test_dataset_dir:", args.test_dataset_dir)
    print("weights_path:", args.weights_path)

if __name__ == "__main__":
    main()
