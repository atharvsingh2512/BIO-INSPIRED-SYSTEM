import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# 1. Load Dataset
data = load_breast_cancer()
X, y = data.data, data.target
num_features = X.shape[1]

# 2. GA Hyperparameters
POP_SIZE = 20        # Number of chromosomes in population
GENERATIONS = 15     # Number of iterations
TOURNAMENT_SIZE = 3  # Selection pressure
CROSSOVER_RATE = 0.8 # Probability of crossover
MUTATION_RATE = 0.05 # Probability of mutating a gene
ALPHA = 0.99         # Importance weight for Accuracy vs Feature Count (1-ALPHA)

# 3. Fitness Function
def calculate_fitness(chromosome, X, y):
    """Evaluates a feature subset based on cross-validation accuracy and size."""
    selected_indices = np.where(chromosome == 1)[0]
    
    # Penalty if no features are selected
    if len(selected_indices) == 0:
        return 0.0
    
    # Train a fast classifier on the selected feature subset
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    scores = cross_val_score(clf, X[:, selected_indices], y, cv=3, n_jobs=-1)
    accuracy = np.mean(scores)
    
    # Fitness formula: balance high accuracy with a small number of features
    feature_penalty = len(selected_indices) / num_features
    fitness = (ALPHA * accuracy) + ((1 - ALPHA) * (1 - feature_penalty))
    return fitness

# 4. GA Operators
def selection(population, fitnesses):
    """Tournament Selection."""
    selected_indices = np.random.choice(len(population), TOURNAMENT_SIZE, replace=False)
    best_index = selected_indices[np.argmax([fitnesses[i] for i in selected_indices])]
    return population[best_index].copy()

def crossover(parent1, parent2):
    """Single-point Crossover."""
    if np.random.rand() < CROSSOVER_RATE:
        point = np.random.randint(1, num_features)
        child1 = np.concatenate((parent1[:point], parent2[point:]))
        child2 = np.concatenate((parent2[:point], parent1[point:]))
        return child1, child2
    return parent1.copy(), parent2.copy()

def mutate(chromosome):
    """Bit-flip Mutation."""
    for i in range(len(chromosome)):
        if np.random.rand() < MUTATION_RATE:
            chromosome[i] = 1 - chromosome[i]  # Flip 0 to 1 or 1 to 0
    return chromosome

# 5. Main Evolutionary Optimization Loop
# Initialize random binary population
population = np.random.randint(2, size=(POP_SIZE, num_features))

best_chromosome = None
best_fitness = -1

print(f"Starting Genetic Algorithm for Feature Selection ({num_features} total features available)...\n")

for gen in range(GENERATIONS):
    # Calculate fitness for entire population
    fitnesses = [calculate_fitness(chrom, X, y) for chrom in population]
    
    # Track the absolute best individual found so far
    max_fit_idx = np.argmax(fitnesses)
    if fitnesses[max_fit_idx] > best_fitness:
        best_fitness = fitnesses[max_fit_idx]
        best_chromosome = population[max_fit_idx].copy()
        
    print(f"Generation {gen+1:02d} | Best Fitness: {best_fitness:.4f} | Features Selected: {int(np.sum(best_chromosome))}")
    
    # Generate the next generation
    next_population = []
    while len(next_population) < POP_SIZE:
        p1 = selection(population, fitnesses)
        p2 = selection(population, fitnesses)
        
        c1, c2 = crossover(p1, p2)
        
        next_population.append(mutate(c1))
        if len(next_population) < POP_SIZE:
            next_population.append(mutate(c2))
            
    population = np.array(next_population)

# 6. Final Results
final_features = np.where(best_chromosome == 1)[0]
print("\n=== Optimization Complete ===")
print(f"Optimal Number of Features: {len(final_features)} / {num_features}")
print(f"Selected Feature Indices  : {final_features}")
print(f"Selected Feature Names    : {data.feature_names[final_features]}")
