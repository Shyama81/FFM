import torch
import torch.nn as nn
print("\n--- Step 5: Defining FFM Model ---")

class FFM(nn.Module):
    def __init__(self, num_features, num_fields, embedding_dim,dropout_prob=0.4):
        super(FFM, self).__init__()
        self.num_features = num_features
        self.num_fields = num_fields
        self.embedding_dim = embedding_dim

        # 1st order (linear) terms: one weight for each unique feature
        self.linear = nn.Embedding(num_features, 1)

        # 2nd order (interaction) terms: the large FFM embedding table
        # It needs space for every feature paired with every field.
        self.embedding = nn.Embedding(num_features * num_fields, embedding_dim)

        # A single global bias term
        self.bias = nn.Parameter(torch.zeros(1))
        self.dropout = nn.Dropout(dropout_prob)

        # Initialize weights for better training stability
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, feature_indices, field_indices):
        # The forward pass defines how data flows through the model

        # --- Linear Part (Σ w_i * x_i) ---
        linear_part = self.linear(feature_indices).sum(dim=1)

        # --- Interaction Part (Σ <v_i,fj, v_j,fi> * xi * xj) ---
        # Map the (feature, field) pairs to the single large embedding table
        ffm_indices = feature_indices * self.num_fields + field_indices
        embeddings= self.embedding(ffm_indices)
        embeddings = self.dropout(embeddings)

        # Use the efficient mathematical formula to calculate all pairwise interactions
        sum_of_squared_vectors = embeddings.sum(dim=1).pow(2)
        squared_sum_of_vectors = embeddings.pow(2).sum(dim=1)

        interaction_part = 0.5 * (sum_of_squared_vectors - squared_sum_of_vectors).sum(dim=1, keepdim=True)

        # --- Combine All Parts ---
        # The final output is a raw score (logit), not a probability
        output = self.bias + linear_part + interaction_part
        #embeddings = self.dropout(embeddings)

        # Return a 1D tensor of shape [batch_size] for the loss function
        return output

print("Model class defined.\n")
