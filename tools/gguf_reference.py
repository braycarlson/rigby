# /// script
# requires-python = "==3.13.*"
# dependencies = ["gguf", "numpy"]
# ///
import numpy

from pathlib import Path

from gguf import GGUFReader, GGUFWriter


root = Path(__file__).resolve().parent.parent
fixture_path = root / 'src' / 'engine' / 'fixtures' / 'tensors.gguf'
model_path = root / 'models' / 'localvqe-v1.4-aec-200K-f32.gguf'
listing_path = root / 'src' / 'audio' / 'echo_canceller' / 'fixtures' / 'tensors.txt'


def main() -> None:
    fixture_write()

    if model_path.exists():
        listing_write()
    else:
        print(f'{model_path} is missing, so the tensor listing is unchanged')


def fixture_write() -> None:
    writer = GGUFWriter(fixture_path, 'fixture')

    writer.add_custom_alignment(64)
    writer.add_uint8('fixture.uint8', 200)
    writer.add_int8('fixture.int8', -3)
    writer.add_uint16('fixture.uint16', 60000)
    writer.add_int16('fixture.int16', -30000)
    writer.add_uint32('fixture.uint32', 7)
    writer.add_int32('fixture.int32', -7)
    writer.add_float32('fixture.float32', 0.25)
    writer.add_bool('fixture.bool', True)
    writer.add_string('fixture.string', 'stored text')

    integers = [1, -2, 3]
    names = ['first', 'second']

    writer.add_array('fixture.integers', integers)
    writer.add_array('fixture.names', names)
    writer.add_uint64('fixture.uint64', 2 ** 40)
    writer.add_int64('fixture.int64', -12)
    writer.add_float64('fixture.float64', 0.125)

    elements = [1.0, 2.0, 3.0]
    vector = numpy.array(elements, dtype=numpy.float32)
    matrix = numpy.arange(6, dtype=numpy.float32).reshape(2, 3)
    volume = (numpy.arange(8, dtype=numpy.float32) * 0.5).reshape(2, 1, 2, 2)

    writer.add_tensor('vector', vector)
    writer.add_tensor('matrix', matrix)
    writer.add_tensor('volume', volume)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(fixture_path.name, fixture_path.stat().st_size)


def listing_write() -> None:
    reader = GGUFReader(model_path)
    lines = []

    for tensor in reader.tensors:
        dimensions = ','.join(str(int(extent)) for extent in tensor.shape)
        line = f'{tensor.name} {dimensions} {int(tensor.data_offset)}'
        lines.append(line)

    text = '\n'.join(lines) + '\n'
    listing_path.write_text(text)

    print(listing_path.name, len(lines))


main()
