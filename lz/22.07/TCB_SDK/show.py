import h5py

def print_hdf5_structure(name, obj):
    print(f"路径: {name}")
    if isinstance(obj, h5py.Dataset):
        print(f"  -> 数据集形状: {obj.shape}, 数据类型: {obj.dtype}\n")

# 请确保把 'data.hdf5' 替换为你文件的实际路径
file_path = 'data.hdf5'
try:
    with h5py.File(file_path, 'r') as f:
        print(f"--- 正在解析 HDF5 文件: {file_path} ---")
        f.visititems(print_hdf5_structure)
except Exception as e:
    print(f"读取失败: {e}")