"""Maintainer CPU preflight, not a GPU receipt. Uses only local assets."""
import argparse
import io
import json

from visual_identity import tensor_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--train-parquet', required=True)
    args = parser.parse_args()
    from PIL import Image
    import pyarrow.parquet as pq
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    first = next(pq.ParquetFile(args.train_parquet).iter_batches(batch_size=1, columns=['images']))
    data = first.to_pylist()[0]['images'][0]['bytes']
    with Image.open(io.BytesIO(data)) as src:
        image = src.convert('RGB')

    def fingerprint(im):
        pixels = processor.image_processor(images=[im], return_tensors='pt')['pixel_values']
        array = pixels.contiguous().cpu().numpy()
        return dict(shape=list(array.shape), dtype=str(array.dtype),
                    tensor_sha256=tensor_identity(str(array.dtype), array.shape, array.tobytes()),
                    image_sha256=tensor_identity('uint8', (im.height, im.width, 3), im.tobytes()))

    expected = fingerprint(image)
    blank = fingerprint(Image.new('RGB', image.size))
    if fingerprint(image) != expected or blank['tensor_sha256'] == expected['tensor_sha256']:
        raise RuntimeError('CPU processor repeat or blank-image control failed')
    print(json.dumps(dict(row=0, image=0, expected=expected, blank_control=blank,
                          scope='CPU processor only; not actor or rollout execution')))


if __name__ == '__main__':
    main()
