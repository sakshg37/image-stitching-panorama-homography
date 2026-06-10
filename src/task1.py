from stitching import stitch_background
import argparse
import os
import utils

def parse_args():
    parser = argparse.ArgumentParser(description="Background stitching pipeline")
    parser.add_argument(
        "--input_path", type=str, default="images/background-stitching",
        help="input image directory")
    parser.add_argument(
        "--output_path", type=str, default="outputs/background_stitching_result.png",
        help="output PNG path")

    args = parser.parse_args()
    return args



def main():
    args = parse_args()
    path, filename = os.path.split(args.output_path)
    os.makedirs(path, exist_ok=True)
    imgs = utils.read_images(args.input_path)
    img = stitch_background(imgs)
    utils.write_image(img, args.output_path)

if __name__ == "__main__":
    main()
