import hashlib

from src.etl.extract import read_chunks, sha256_file


def make_csv(tmp_path, n=5):
    path = tmp_path / "mini.csv"
    lines = ["step,amount"] + [f"{i},{i * 10}" for i in range(1, n + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_sha256_matches_hashlib(tmp_path):
    path = make_csv(tmp_path)
    expected = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert sha256_file(path) == expected
    assert sha256_file(path, block_size=7) == expected


def test_sha256_is_lowercase_hex_64(tmp_path):
    h = sha256_file(make_csv(tmp_path))
    assert len(h) == 64 and h == h.lower()


def test_sha256_changes_with_content_not_name(tmp_path):
    a = make_csv(tmp_path)
    b = tmp_path / "renamed.csv"
    b.write_bytes(open(a, "rb").read())
    assert sha256_file(a) == sha256_file(str(b))
    c = tmp_path / "other.csv"
    c.write_text("step,amount\n1,999\n", encoding="utf-8")
    assert sha256_file(a) != sha256_file(str(c))


def test_row_numbers_start_at_1_and_are_continuous(tmp_path):
    path = make_csv(tmp_path, n=5)
    numbers = []
    for chunk in read_chunks(path, chunk_size=2):
        numbers.extend(chunk["source_row_number"].tolist())
    assert numbers == [1, 2, 3, 4, 5]