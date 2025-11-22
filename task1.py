import numpy as np

def compute(M):
    A = np.array(M)

    rows, cols = A.shape

    if rows != cols:
        print("Matrix must be square")

        return

    eigenvalues, eigenvectors = np.linalg.eig(A)

    eigenvalues = np.real(eigenvalues)

    for i in range(len(eigenvalues)):
        lambda_val = eigenvalues[i]
        v = eigenvectors[:, i]

        Av = A @ v

        lambda_v = lambda_val * v

        print(f"Eigenvalue {i+1}: {lambda_val}")
        print(f"Corresponding Eigenvector: {v}")
        print(f"A·v = {Av}")
        print(f"λ·v = {lambda_v}")
        
        if np.allclose(Av, lambda_v):
            print("Verification successful: A·v == λ·v.")
        else:
            print("Verification failed: A·v != to λ·v.")
            
    return eigenvalues, eigenvectors

m_2x2 = [[2, 2], [4, 3]]
print("--- Verifying a 2x2 Matrix ---")
compute(m_2x2)

m_3x3 = [[1, 2, 3], [3, -5, 4], [7, -6, 9]]
print("\n--- Verifying a 3x3 Matrix ---")
compute(m_3x3)
