#To estimate the model parameters for an HMM
import math

def log_sum_exp(log_probs):
    max_log_prob = max(log_probs)
    return max_log_prob + math.log(sum(math.exp(log_prob - max_log_prob) for log_prob in log_probs))

def baum_welch(A, B, pi, observations, max_iterations=40, epsilon=1e-6):
    N = len(A)  # 状态数
    M = len(B[0])  # 观测符号数
    T = len(observations)  # 观测序列长度

    # 添加平滑
    smooth = 1e-10

    # Convert to log probabilities
    log_A = [[math.log(max(a,smooth)) for a in row] for row in A]
    log_B = [[math.log(max(b,smooth)) for b in row] for row in B]
    log_pi = [math.log(max(p,smooth)) for p in pi[0]]

    for iteration in range(max_iterations):
        log_alpha = forward(log_A, log_B, log_pi, observations)
        log_beta = backward(log_A, log_B, observations)
        
        # Calculate log_gamma and log_xi
        log_gamma = [[0 for _ in range(N)] for _ in range(T)]
        log_xi = [[[0 for _ in range(N)] for _ in range(N)] for _ in range(T-1)]
        
        for t in range(T):
            log_denominator = log_sum_exp([log_alpha[t][i] + log_beta[t][i] for i in range(N)])
            for i in range(N):
                log_gamma[t][i] = log_alpha[t][i] + log_beta[t][i] - log_denominator
                if t == T-1:
                    continue
                for j in range(N):
                    log_xi[t][i][j] = (log_alpha[t][i] + log_A[i][j] + log_B[j][observations[t+1]] + 
                                       log_beta[t+1][j] - log_denominator)

        # Update model parameters
        for i in range(N):
            log_pi[i] = log_gamma[0][i]
            for j in range(N):
                log_A[i][j] = log_sum_exp([log_xi[t][i][j] for t in range(T-1)]) - \
                              log_sum_exp([log_gamma[t][i] for t in range(T-1)])
            for k in range(M):
                log_B[i][k] = log_sum_exp([log_gamma[t][i] for t in range(T) if observations[t] == k]) - \
                              log_sum_exp([log_gamma[t][i] for t in range(T)])

        # Check convergence
        log_likelihood = log_sum_exp(log_alpha[T-1])
        if iteration > 0 and abs(log_likelihood - prev_log_likelihood) < epsilon:
            break

        prev_log_likelihood = log_likelihood

    # Convert back to probabilities
    A_estimated = [[math.exp(log_a) for log_a in row] for row in log_A]
    B_estimated = [[math.exp(log_b) for log_b in row] for row in log_B]

    return A_estimated, B_estimated

def forward(log_A, log_B, log_pi, observations):
    N = len(log_A)
    T = len(observations)
    log_alpha = [[float('-inf') for _ in range(N)] for _ in range(T)]
    
    # Initialization
    for i in range(N):
        log_alpha[0][i] = log_pi[i] + log_B[i][observations[0]]
    
    # Recursion
    for t in range(1, T):
        for j in range(N):
            log_alpha[t][j] = log_sum_exp([log_alpha[t-1][i] + log_A[i][j] for i in range(N)]) + log_B[j][observations[t]]
    
    return log_alpha

def backward(log_A, log_B, observations):
    N = len(log_A)
    T = len(observations)
    log_beta = [[float('-inf') for _ in range(N)] for _ in range(T)]
    
    # Initialization
    for i in range(N):
        log_beta[T-1][i] = 0
    
    # Recursion
    for t in range(T-2, -1, -1):
        for i in range(N):
            log_beta[t][i] = log_sum_exp([log_A[i][j] + log_B[j][observations[t+1]] + log_beta[t+1][j] for j in range(N)])
    
    return log_beta

def reshape_matrix(matrix_data, rows, cols):
    if len(matrix_data) != rows * cols:
        raise ValueError("The number of elements does not match the specified dimensions.")
    
    matrix = []
    for i in range(rows):
        row = matrix_data[i * cols:(i + 1) * cols]
        matrix.append(row)
    
    return matrix

def parse_matrix(input_string):
    components = list(map(float, input_string.split()))
    rows = int(components[0])
    cols = int(components[1])
    matrix_data = components[2:]
    matrix = reshape_matrix(matrix_data, rows, cols)
    return matrix

def print_matrix(matrix):
    rows, cols = len(matrix), len(matrix[0])
    print(f"{rows} {cols}", end=" ")
    for row in matrix:
        for elem in row:
            print(f"{elem:.6f}", end=" ")
    print()

# Test
# transition_matrix = "4 4 0.2 0.4 0.2 0.2 0.4 0.2 0.2 0.2 0.2 0.2 0.2 0.4 0.2 0.2 0.4 0.2"
# emission_matrix = "4 4 0.7 0.1 0.1 0.1 0.1 0.7 0.1 0.1 0.1 0.1 0.7 0.1 0.1 0.1 0.1 0.7"
# initial_matrix = "1 4 1.0 0.0 0.0 0.0 "
# observations_input ="1000 1 0 1 0 2 3 0 1 0 1 2 3 2 0 1 0 3 2 3 2 3 2 1 0 1 0 1 2 3 2 0 2 1 0 1 3 2 3 2 3 2 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 2 3 2 0 1 0 1 2 3 2 3 0 3 2 1 0 3 2 1 2 3 0 1 0 1 2 0 3 0 1 0 3 0 1 2 3 1 2 3 2 1 0 1 0 3 2 3 2 1 2 1 0 2 1 3 2 3 2 3 1 0 1 0 3 2 3 2 0 1 0 2 1 0 1 0 3 1 0 1 0 2 1 0 3 2 3 2 3 2 3 0 1 2 1 0 1 0 1 0 3 2 3 2 0 1 3 2 3 2 3 0 1 0 3 2 3 2 3 0 1 3 2 3 1 0 1 0 3 1 0 1 2 3 0 1 0 3 2 3 0 1 0 1 2 1 0 3 0 1 0 1 3 2 3 1 0 1 2 1 0 3 2 1 0 2 3 1 2 3 2 3 2 3 2 3 0 3 0 1 2 3 2 1 3 2 0 3 2 3 2 3 2 1 0 1 3 0 1 3 2 3 2 0 3 2 3 2 3 2 3 0 1 0 1 2 3 2 3 2 1 0 1 0 3 0 1 0 2 3 0 1 0 1 0 1 2 1 0 1 0 1 3 2 3 2 3 2 3 0 2 1 2 3 2 3 2 0 1 0 1 0 1 0 3 2 3 2 3 0 1 0 1 0 2 3 2 3 2 3 2 3 2 1 0 2 3 2 3 0 1 2 3 2 1 0 1 2 0 3 1 0 1 0 3 0 2 3 1 0 1 2 1 2 3 0 3 0 1 0 3 2 1 0 1 0 3 2 0 1 0 1 2 3 0 3 2 1 0 3 2 0 1 0 1 0 1 0 1 0 1 2 0 1 3 2 3 2 3 0 2 1 0 3 2 1 0 1 0 1 0 2 3 2 1 0 1 0 1 0 1 2 3 0 1 2 0 1 0 1 0 1 0 1 0 3 2 1 0 1 0 1 0 1 2 3 2 3 0 1 0 1 0 3 2 3 2 1 2 1 0 1 0 1 2 3 2 3 2 3 2 3 0 3 0 1 0 3 2 3 2 3 2 1 2 3 2 3 2 3 0 1 3 0 2 1 0 1 0 1 3 0 1 0 1 0 1 0 3 2 3 2 1 0 1 3 1 0 1 0 3 0 1 0 2 3 2 3 2 3 2 3 2 1 2 3 2 3 2 1 0 1 0 1 2 3 2 3 2 1 0 1 2 1 0 1 3 0 3 2 3 2 3 0 1 0 1 2 3 2 1 0 1 0 1 3 2 1 0 3 2 1 0 3 2 3 2 0 1 0 1 2 3 0 2 3 2 3 2 1 0 1 2 3 2 1 0 1 3 2 0 1 2 3 0 2 3 2 3 0 1 0 1 2 3 2 0 1 0 3 2 0 1 0 1 0 1 0 1 0 1 0 1 3 2 3 2 1 2 3 2 1 0 1 0 1 0 1 0 3 0 1 0 1 0 3 0 1 0 1 2 3 0 1 0 3 0 1 0 1 0 1 2 3 0 1 0 3 0 1 0 1 2 3 0 1 0 1 2 1 3 0 1 0 1 0 1 0 3 2 3 2 3 2 1 0 1 0 1 3 0 3 0 1 2 3 1 3 2 3 2 1 3 1 2 1 0 1 0 1 0 2 1 0 1 0 1 2 3 2 1 0 2 3 2 3 2 3 2 3 0 3 2 3 0 1 2 3 2 3 2 3 2 3 1 0 1 0 1 0 1 2 0 3 0 3 2 0 3 2 1 0 1 0 1 0 1 2 3 2 3 2 1 2 3 0 1 0 3 2 0 3 2 0 1 0 1 0 3 0 1 0 1 2 3 2 3 2 1 0 1 0 1 2 3 2 3 2 3 2 1 0 1 0 1 0 3 0 1 2 1 0 3 2 3 2 3 2 0 3 2 3 2 3 0 1 2 3 1 0 1 0 3 2 3 2 1 2 3 0 3 2 3 2 3 2 1 2 3 2 3 2 1 2 3 2 3 2 3 2 1 0 1 0 1 0 3 2 3 0 3 2 3 2 3 0 1 2 1 0 3 0 3 2 3 2 3 2 0 1 2 3 0 1 0 1 2 0 1 0 1 0 1 0 1 3 2 1 0 1 0 1 0 1 0 3 2 3 2 1 0 1 0 1 0 3 2 1 0 1 0 1 0 1 3 2 3 0 3 0 1 "

transition_matrix =  input()
emission_matrix =  input()
initial_matrix = input()
observations_input = input()

# Define the matrices based on the sample input
A = parse_matrix(transition_matrix)
B = parse_matrix(emission_matrix)
pi = parse_matrix(initial_matrix)

observations_list = observations_input.split()
observations = list(map(int, observations_list[1:]))

# 训练模型
A_estimated, B_estimated = baum_welch(A, B, pi, observations)

# 输出结果
print_matrix(A_estimated)
print_matrix(B_estimated)
