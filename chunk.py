file_path = 'data.md'

def read_data(file_path) -> str:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = f.read()
    return data

def get_chunks() -> list[str]:
    data = read_data(file_path)
    chunks = data.split('\n\n')
    
    result = []
    header = ""
    for c in chunks:
        if c.startswith("#"):
            header += f"{c}\n"
        else:
            result.append(f"{header}{c}")
            header = ""

    return result

if __name__ == '__main__':
    chunks = get_chunks()
    for c in chunks:
        print(c)
        print('--------')