import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("train_dataset_dir", help="Parent directory of training dataset (image-folder format)")
    p.add_argument("model_config_path", help="Path to model configuration file")
    args = p.parse_args()

    print("TRAIN invoked")
    print("train_dataset_dir:", args.train_dataset_dir)
    print("model_config_path:", args.model_config_path)

if __name__ == "__main__":
    main()
