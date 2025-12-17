# 打开源文件
with open('sample.txt', 'r', encoding='utf-8') as source_file:
    # 读取所有行
    lines = source_file.readlines()

# 打开目标文件
with open('output.txt', 'w', encoding='utf-8') as target_file:
    # 逐行处理
    for line in lines:
        # 去除行尾的换行符，并逐个写入目标文件
        for char in line.strip():
            target_file.write(char + '\n')
