import Matrix

def main():
    # Продажи книг и комиксов за каждый день
    X = Matrix.Matrix(data=[[5, 3], [2, 4], [7, 5], [9, 13]])
    print(X)
    print()

    # Вектор средних значений
    mu = Matrix.average_vector(X)
    print(mu)
    print()

    # Матрица центрированных данных
    B = Matrix.centered_data_matrix(X, mu)
    print(B)
    print()

    # Ковариационная матрица
    C = Matrix.covariance_matrix(B)
    print(C)
    print()

    # QR-разложение
    Q, R = Matrix.Givens_QR(C)
    print(Q)
    print()
    print(R)
    print()

    print(Q * R)


if __name__ == "__main__":
    main()