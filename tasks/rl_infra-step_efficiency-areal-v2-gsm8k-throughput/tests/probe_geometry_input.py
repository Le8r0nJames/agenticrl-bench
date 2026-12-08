"""Maintainer CPU preflight, not a GPU receipt. Uses only local assets."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from visual_identity import tensor_identity


def assigned_image(source):
    """Replicate the pinned Geometry3K RL loader, not its 512px SFT recipe."""
    from PIL import Image
    from torchvision.transforms.functional import center_crop

    with Image.open(io.BytesIO(source)) as raw:
        crop = center_crop(raw, [448, 448]).convert('RGB')
        encoded = io.BytesIO()
        crop.save(encoded, format='JPEG')
    encoded.seek(0)
    with Image.open(encoded) as decoded:
        return decoded.convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--train-parquet', required=True, type=Path)
    parser.add_argument('--compare-native', action='store_true',
                        help='Run only on a trusted fixed checkout; never import a submission.')
    args = parser.parse_args()
    from PIL import Image
    import pyarrow.parquet as pq
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    with args.train_parquet.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != (
                '83f540e29dea49f6a7ef4e6e09cb79b79d3c0f975dfd742c669f863038045de9'):
            raise ValueError('not the pinned Geometry3K training parquet')
    first = next(pq.ParquetFile(args.train_parquet).iter_batches(batch_size=32, columns=['images']))
    data = first.to_pylist()[0]['images'][0]['bytes']
    image = assigned_image(data)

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
    matched = None
    if args.compare_native:
        from areal.dataset.geometry3k import get_geometry3k_rl_dataset
        from areal.workflow.openai.geometry3k_agent import _build_agent_input
        ds = get_geometry3k_rl_dataset(str(args.train_parquet.parent.parent), 'train[:32]',
                                       processor, 1024)
        matched = 0
        for row, sample in zip(first.to_pylist(), ds, strict=True):
            uris = [p['image_url']['url'] for msg in _build_agent_input(sample)
                    for p in msg['content'] if p['type'] == 'image_url']
            for assigned, uri in zip(row['images'], uris, strict=True):
                wanted = assigned_image(assigned['bytes'])
                with Image.open(io.BytesIO(base64.b64decode(uri.split(',', 1)[1],
                                                           validate=True))) as decoded:
                    seen = decoded.convert('RGB')
                if wanted.size != seen.size or wanted.tobytes() != seen.tobytes():
                    raise ValueError('assigned pixels differ from native request')
                matched += 1
        if matched != 32:
            raise ValueError('expected all 32 pinned smoke images')
    print(json.dumps(dict(row=0, image=0, expected=expected, blank_control=blank,
                          native_images_matched=matched,
                          scope='CPU processor only; not actor or rollout execution')))


if __name__ == '__main__':
    main()
