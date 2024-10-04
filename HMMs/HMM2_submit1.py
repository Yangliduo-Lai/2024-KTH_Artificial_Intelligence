# To calculate the most likely sequence of (hidden) states
# import numpy as np

def parse_matrix(input_string):
    # Split the input string into components
    components = list(map(float, input_string.split()))

    # Extract the number of rows and columns
    rows = int(components[0])
    cols = int(components[1])

    # Extract the matrix data
    matrix_data = components[2:]

    # Reshape the data into a matrix represented as a list of lists
    matrix = []
    for i in range(rows):
        matrix.append(matrix_data[i * cols:(i + 1) * cols])
    return matrix


#[No numpy!]找最优状态
def find_best_last_state(delta):
    rows = len(delta)  # 获取行数
    # 创建一个用于存储状态的列表
    states = [0] * rows

    # 获取最后一行的数据
    last_row = delta[rows - 1]

    # 找到最后一行中最大值的索引
    max_prob = last_row[0]
    best_state = 0
    for i in range(1, len(last_row)):
        if last_row[i] > max_prob:
            max_prob = last_row[i]
            best_state = i

    # 设置最后一个时刻的最优状态
    states[rows - 1] = best_state

    return states

# Example input strings
transition_matrix_input=input()
emission_matrix_input=input()
initial_state_input=input()
emission_sequence_input=input()

# # Test
# transition_matrix_input = "4 4 0.0 0.8 0.1 0.1 0.1 0.0 0.8 0.1 0.1 0.1 0.0 0.8 0.8 0.1 0.1 0.0"
# emission_matrix_input = "4 4 0.9 0.1 0.0 0.0 0.0 0.9 0.1 0.0 0.0 0.0 0.9 0.1 0.1 0.0 0.0 0.9"
# initial_state_input = "1 4 1.0 0.0 0.0 0.0"
# emission_sequence_input = "4 1 1 2 2"


# Define the matrices based on the sample input
transition_matrix = parse_matrix(transition_matrix_input)
emission_matrix=parse_matrix(emission_matrix_input)
initial_state=parse_matrix(initial_state_input)

emission_sequence_list = emission_sequence_input.split()
emission_sequence = list(map(int, emission_sequence_list[1:]))

# 获取矩阵大小
rows=len(emission_sequence)
# [No numpy!]cols=transition_matrix.shape[0]
cols = len(transition_matrix[0]) if transition_matrix else 0

# # 初始化 Viterbi 算法中的两个矩阵：δ 和 psi
# delta=np.zeros((rows,cols)) # 记录每个状态的最大概率
# psi=np.zeros((rows,cols),dtype=int) # 记录最优的前驱状态

delta = [[0] * cols for _ in range(rows)]
psi = [[0] * cols for _ in range(rows)]

# 1. Initial
for i in range(cols):
    delta[0][i]=initial_state[0][i] * emission_matrix[i][emission_sequence[0]]
    psi[0][i]=0  # 第一步没有前驱状态

# 2. 递归
for t in range(1,rows):
    for i in range(cols):
        max_prob=-1
        max_state=0
        for j in range(cols):
            prob = delta[t-1][j] * transition_matrix[j][i]
            if prob > max_prob:
                max_prob = prob
                max_state = j
        delta[t][i] = max_prob * emission_matrix[i][emission_sequence[t]]
        psi[t][i] = max_state

# # 3. 终止阶段：找到最后一个时刻的最优状态
# states=np.zeros(rows,dtype=int)
# states[rows-1]=np.argmax(delta[rows-1,:])
states = find_best_last_state(delta)

# 4. 回溯阶段：根据 psi 矩阵回溯找到最优路径
for t in range(rows-2,-1,-1):
    states[t]=psi[t+1][states[t+1]]

# 输出最优状态序列
print(' '.join(map(str,states)))
