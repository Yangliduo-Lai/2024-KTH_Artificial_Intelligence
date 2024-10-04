# To calculate the probability to observe a certain emission sequence given a HMM model
# Function to parse the input matrix from a string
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


# Function to perform the forward algorithm
def forward_algorithm(transition_matrix, emission_matrix, initial_state, emissions):
    # Number of states and number of observations
    num_states = len(transition_matrix)

    # Initialize the forward probabilities
    forward_probs = [0] * num_states

    # Initial step: calculate the initial forward probabilities
    first_emission = emissions[0]
    for state in range(num_states):
        forward_probs[state] = initial_state[0][state] * emission_matrix[state][first_emission]

    # Iterate over the emission sequence
    for t in range(1, len(emissions)):
        next_emission = emissions[t]
        new_forward_probs = [0] * num_states

        # Update the forward probabilities for the next time step
        for state in range(num_states):
            new_prob = 0
            for prev_state in range(num_states):
                new_prob += forward_probs[prev_state] * transition_matrix[prev_state][state]

            # Multiply by the emission probability for the current emission
            new_forward_probs[state] = new_prob * emission_matrix[state][next_emission]

        # Update the forward probabilities
        forward_probs = new_forward_probs

    # Sum the forward probabilities for the final result
    total_probability = sum(forward_probs)
    return total_probability


# # Example input strings for matrices and emissions
# transition_matrix_input = "4 4 0.0 0.8 0.1 0.1 0.1 0.0 0.8 0.1 0.1 0.1 0.0 0.8 0.8 0.1 0.1 0.0"
# emission_matrix_input = "4 4 0.9 0.1 0.0 0.0 0.0 0.9 0.1 0.0 0.0 0.0 0.9 0.1 0.1 0.0 0.0 0.9"
# initial_state_input = "1 4 1.0 0.0 0.0 0.0"
# emissions_input = "8 0 1 2 3 0 1 2 3" #including  the number of emissions and the sequence of emissions itself

# Prepare the input for each matrix by joining corresponding lines
transition_matrix_input = input()
emission_matrix_input = input()
initial_state_input = input()
emissions_input = input()

# Parse the matrices
transition_matrix = parse_matrix(transition_matrix_input)
emission_matrix = parse_matrix(emission_matrix_input)
initial_state = parse_matrix(initial_state_input)
temp_emissions = emissions_input.split()
num_emissions = int(temp_emissions[0])
emissions = list(map(int, temp_emissions[1:]))

# Perform the forward algorithm
probability = forward_algorithm(transition_matrix, emission_matrix, initial_state, emissions)

# Output the result
print(probability)

