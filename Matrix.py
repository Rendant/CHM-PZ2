EPS = 0.001


class Matrix:
    # Создание матрицы из данных или по заданным размерам и заполнению
    def __init__(self, data=None, rows=None, cols=None, fill=0):
        if data is not None:

            row_length = len(data[0])

            self.data = [row[:] for row in data]
            self.rows = len(data)
            self.cols = row_length
            return

        if rows is None or cols is None:
            raise ValueError("Введите данные матрицы или кол-во строк и столбцов.")

        self.rows = rows
        self.cols = cols
        self.data = []
        for _ in range(rows):
            row = []
            for _ in range(cols):
                row.append(fill)
            self.data.append(row)

    # Вывод матрицы
    def __str__(self):
        return "\n".join(" ".join(f"{value:.3f}" for value in row) for row in self.data)

    # Сложение матриц
    def __add__(self, other):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Матрицы должны быть одинаковой размерности.")

        result = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(self.data[i][j] + other.data[i][j])
            result.append(row)
        return Matrix(result)

    # Вычитание матриц
    def __sub__(self, other):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Матрицы должны быть одинаковой размерности.")

        result = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(self.data[i][j] - other.data[i][j])
            result.append(row)
        return Matrix(result)

    # Усножение матрицы на матрицу или на скаляр
    def __mul__(self, other):
        if isinstance(other, Matrix):
            if self.cols != other.rows:
                raise ValueError("Кол-во столбцов первой матрицы должно быть равно кол-ву строк второй матрицы.")

            result = []
            for i in range(self.rows):
                row = []
                for j in range(other.cols):
                    value = 0
                    for k in range(self.cols):
                        value += self.data[i][k] * other.data[k][j]
                    row.append(value)
                result.append(row)
            return Matrix(result)

        if isinstance(other, (int, float)):
            result = []
            for i in range(self.rows):
                row = []
                for j in range(self.cols):
                    row.append(self.data[i][j] * other)
                result.append(row)
            return Matrix(result)

        raise TypeError("Можно умножать только матрицу на матрицу или на скаляр.")

    # Транспонирование матрицы
    def transpose(self):
        result = []
        for j in range(self.cols):
            row = []
            for i in range(self.rows):
                row.append(self.data[i][j])
            result.append(row)
        return Matrix(result)


# Создание еденичной матрицы
def ones_matrix(size):
    data = []
    for i in range(size):
        row = []
        for j in range(size):
            if i == j:
                row.append(1)
            else:
                row.append(0)
        data.append(row)
    return Matrix(data=data)


# Вектор средних значений
def average_vector(matrix):
    mu = Matrix(rows=matrix.cols, cols=1)
    for j in range(matrix.cols):
        for i in range(matrix.rows):
            mu.data[j][0] += matrix.data[i][j]
    mu = mu * (1 / matrix.rows)
    return mu

# Матрица центрированных данных
def centered_data_matrix(matrix, mu):
    B = Matrix(rows=matrix.rows, cols=matrix.cols)
    B = matrix - Matrix(rows=matrix.rows, cols=1, fill=1) * mu.transpose()
    return B

# Ковариационная матрица
def covariance_matrix(B):
    n = B.rows
    C = (B.transpose() * B) * (1 / (n - 1))
    return C


# QR-разложение методом вращений Гивенса
def Givens_QR(matrix, EPS=EPS):
    m, n = matrix.rows, matrix.cols
    # Копирование матрцы
    R = Matrix(data=[row[:] for row in matrix.data])
    # Создание еденичной матрицы для Q
    Q = ones_matrix(m)

    # Проход по элементам матрицы ниже главной диагонали
    for j in range(min(m, n)):
        for i in range(j + 1, m):
            a = R.data[j][j]
            b = R.data[i][j]

            # Если элемент меньше машинного нуля - пропускаем
            if abs(b) < EPS:
                continue

            # Вычесление косинуса и синуса для матрицы вращения
            r = (a**2 + b**2) ** 0.5
            c = a / r
            s = b / r

            # Создание матрицы вращения
            G = ones_matrix(m)
            G.data[j][j] = c
            G.data[j][i] = s
            G.data[i][j] = -s
            G.data[i][i] = c

            R = G * R
            Q = Q * G.transpose()

    return Q, R
