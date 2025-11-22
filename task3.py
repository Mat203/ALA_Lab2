import numpy as np

def encrypt_message(message, key_matrix):

    # P * D * P-1
    message_vector = np.array([ord(char) for char in message])
    
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    
    diagonalized_key_matrix = np.dot(np.dot(eigenvectors, np.diag(eigenvalues)), np.linalg.inv(eigenvectors))
    
    encrypted_vector = np.dot(diagonalized_key_matrix, message_vector)
    
    return encrypted_vector

def decrypt_message(encrypted_vector, key_matrix):

    # P * D^-1 * P^-1
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    
    inv_eigenvalues_diag = np.diag(1 / eigenvalues)
    
    inv_key_matrix = eigenvectors @ inv_eigenvalues_diag @ np.linalg.inv(eigenvectors)
    
    decrypted_vector = inv_key_matrix @ encrypted_vector

    real_vector = np.real(decrypted_vector) 
    int_vector = np.round(real_vector).astype(int) 
    decrypted_message = "".join([chr(num) for num in int_vector]) 
    
    return decrypted_message



print("--- Check of encryption and decryption ---")

original_message = "Hello, World!"
print(f"Original message: '{original_message}'")

message_length = len(original_message)
key_matrix = np.random.randint(0, 256, (message_length, message_length))
print(f"Key matrix {key_matrix.shape}")

encr = encrypt_message(original_message, key_matrix)
print(f"Encrypted vector {encr}...")

decrypted_message = decrypt_message(encr, key_matrix)
print(f"Decrypted mesage: {decrypted_message}")

if original_message == decrypted_message:
    print("Done")
else:
    print("Error")