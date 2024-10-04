# Predicting most likely current emission
# [No Numpy!]import numpy as np
# [No Numpy!]from numpy.matrixlib.defmatrix import matrix

def parse_matrix(input_string):
    # Split the input string into components
    components = list(map(float, input_string.split()))
    
    # Extract the number of rows and columns
    rows = int(components[0])
    cols = int(components[1])
    
    # Extract the matrix data
    matrix_data = components[2:]
    
    # [No numpy!]Reshape the data into the specified matrix shape
    # matrix = np.array(matrix_data).reshape(rows, cols)
    matrix = []
    for i in range(rows):
        matrix.append(matrix_data[i * cols:(i+1) * cols])
    return matrix

# define matrix multiply manually
def matrix_multiply(A,B):
    A_rows = len(A)
    A_cols = len(A[0])
    B_rows = len(B)
    B_cols = len(B[0])

    matmul = [[0] * B_cols for _ in range(A_rows)]

    for j in range(A_rows):
        for k in range(B_cols):
            for l in range(A_cols):
                matmul[j][k] += A[j][l] * B[l][k]
    return matmul


# [No Numpy!]Function to flatten a 2D matrix into a 1D list
def flatten_matrix(matrix):
    return [elem for row in matrix for elem in row]

# # Example input strings
transition_matrix_input = input()
emission_matrix_input = input()
initial_state_input = input()

# # test
# transition_matrix_input = "4 4 0.2 0.5 0.3 0.0 0.1 0.4 0.4 0.1 0.2 0.0 0.4 0.4 0.2 0.3 0.0 0.5"
# emission_matrix_input = "4 3 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 0.2 0.6 0.2"
# initial_state_input = "1 4 0.0 0.0 0.0 1.0"


# Parse each matrix
transition_matrix = parse_matrix(transition_matrix_input)
emission_matrix = parse_matrix(emission_matrix_input)
initial_state = parse_matrix(initial_state_input)

# Perform matrix multiplication
state_distribution = matrix_multiply(initial_state, transition_matrix)
obs_distribution = matrix_multiply(state_distribution, emission_matrix)

# Format the output
rows = len(obs_distribution)
cols = len(obs_distribution[0])


# Flatten the obs_distribution matrix
flattened_obs_distribution = flatten_matrix(obs_distribution)
formatted_output = f"{rows} {cols} " + " ".join(map(str, flattened_obs_distribution))

print(formatted_output)
