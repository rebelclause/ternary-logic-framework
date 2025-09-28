import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import os

class TernaryTreeNode:
    """A node in the ternary tree."""
    def __init__(self, value):
        self.value = value
        self.children = [None, None, None]  # Three children for ternary tree

class TernaryTree:
    """A ternary tree to hold distribution values."""
    def __init__(self):
        self.root = None
        self.node_count = 0

    def insert(self, value):
        """Insert a value into the ternary tree."""
        if self.root is None:
            self.root = TernaryTreeNode(value)
            self.node_count = 1
        else:
            self._insert_recursively(self.root, value)

    def _insert_recursively(self, node, value, depth=0, max_depth=10):
        """Helper method to insert value into the tree recursively with depth limit."""
        if depth >= max_depth:
            # If we've reached max depth, just replace the node's value
            node.value = value
            return
            
        # Simple insertion strategy: use value modulo 3 to determine child index
        child_index = hash(str(value)) % 3
        
        if node.children[child_index] is None:
            node.children[child_index] = TernaryTreeNode(value)
            self.node_count += 1
        else:
            self._insert_recursively(node.children[child_index], value, depth + 1, max_depth)
    
    def get_tree_stats(self):
        """Get statistics about the tree structure."""
        if self.root is None:
            return {"nodes": 0, "max_depth": 0, "leaf_nodes": 0}
        
        def traverse(node, depth=0):
            if node is None:
                return {"max_depth": depth, "leaf_count": 0}
            
            is_leaf = all(child is None for child in node.children)
            leaf_count = 1 if is_leaf else 0
            max_depth = depth
            
            for child in node.children:
                if child is not None:
                    child_stats = traverse(child, depth + 1)
                    max_depth = max(max_depth, child_stats["max_depth"])
                    leaf_count += child_stats["leaf_count"]
            
            return {"max_depth": max_depth, "leaf_count": leaf_count}
        
        stats = traverse(self.root)
        return {
            "nodes": self.node_count,
            "max_depth": stats["max_depth"],
            "leaf_nodes": stats["leaf_count"]
        }

def gaussian_distribution(mu, sigma, num_samples):
    """Generate samples from a Gaussian distribution."""
    return np.random.normal(mu, sigma, num_samples)

def cauchy_distribution(x0, gamma, num_samples):
    """Generate samples from a Cauchy distribution."""
    return np.random.standard_cauchy(size=num_samples) * gamma + x0

def visualize_distribution(samples, title, output_dir="plots"):
    """Visualize the distribution of samples and save to file."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.hist(samples, bins=30, density=True, alpha=0.7, edgecolor='black')
    plt.title(title)
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    
    # Save the plot
    filename = title.lower().replace(' ', '_').replace('(', '').replace(')', '') + '.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {filepath}")
    
    # Clear the figure to free memory
    plt.close()

# Feed Forward Neural Network Layer
def feed_forward(X, weights, bias):
    """Perform a feedforward operation."""
    return np.dot(weights, X) + bias

# Example implementation of Back Propagation for GANs
def back_propagation(d_loss, weights, learning_rate):
    """Update weights based on the loss."""
    for i in range(len(weights)):
        weights[i] -= learning_rate * d_loss[i]

def main():
    print("Starting Ternary Distribution Analysis...")
    
    # Initialize distributions
    num_samples = 1000
    mu, sigma = 0, 1
    x0, gamma = 0, 1

    print(f"Generating {num_samples} samples for each distribution...")
    
    # Generate samples
    gaussian_samples = gaussian_distribution(mu, sigma, num_samples)
    cauchy_samples = cauchy_distribution(x0, gamma, num_samples)
    
    print(f"Gaussian samples - Mean: {np.mean(gaussian_samples):.3f}, Std: {np.std(gaussian_samples):.3f}")
    print(f"Cauchy samples - Mean: {np.mean(cauchy_samples):.3f}, Std: {np.std(cauchy_samples):.3f}")

    # Visualize distributions
    print("Creating visualizations...")
    visualize_distribution(gaussian_samples, 'Gaussian Distribution')
    visualize_distribution(cauchy_samples, 'Cauchy Distribution')

    # Initialize ternary trees
    print("Building ternary trees...")
    gaussian_tree = TernaryTree()
    cauchy_tree = TernaryTree()

    # Insert samples into ternary trees with progress indication
    print("Inserting Gaussian samples into ternary tree...")
    for i, sample in enumerate(gaussian_samples):
        gaussian_tree.insert(sample)
        if (i + 1) % 100 == 0:
            print(f"  Inserted {i + 1}/{num_samples} Gaussian samples")

    print("Inserting Cauchy samples into ternary tree...")
    for i, sample in enumerate(cauchy_samples):
        cauchy_tree.insert(sample)
        if (i + 1) % 100 == 0:
            print(f"  Inserted {i + 1}/{num_samples} Cauchy samples")
    
    # Print tree statistics
    print("\n=== Tree Statistics ===")
    gaussian_stats = gaussian_tree.get_tree_stats()
    cauchy_stats = cauchy_tree.get_tree_stats()
    
    print(f"Gaussian Tree - Nodes: {gaussian_stats['nodes']}, Max Depth: {gaussian_stats['max_depth']}, Leaves: {gaussian_stats['leaf_nodes']}")
    print(f"Cauchy Tree   - Nodes: {cauchy_stats['nodes']}, Max Depth: {cauchy_stats['max_depth']}, Leaves: {cauchy_stats['leaf_nodes']}")
    
    print("\nAnalysis complete! Check the 'plots' directory for visualization outputs.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"An error occurred: {e}")
