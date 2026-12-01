def load_data_path(root, file_name_txt, data_type):
    with open(file_name_txt, 'r') as f:
        data_path = f.readlines()
    data_path = [root + x.strip() + data_type for x in data_path]
    return data_path

def read_paths(filepath):
    path_list = []
    with open(filepath) as f:
        while True:
            path = f.readline().rstrip('\n')
            if path == '':
                break
            path_list.append(path)
    return path_list
