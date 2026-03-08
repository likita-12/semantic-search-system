import numpy as np
import skfuzzy as fuzz

def fuzzy_cluster(embeddings, n_clusters=10):

    # convert embeddings to numpy array
    data = np.array(embeddings).T

    # fuzzy c-means clustering
    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
        data,
        c=n_clusters,
        m=2,
        error=0.005,
        maxiter=1000
    )

    return cntr, u