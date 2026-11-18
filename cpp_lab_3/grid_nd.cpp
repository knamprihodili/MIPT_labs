#include <iostream>
#include <deque>
#include <utility>
#include <cassert>

template <typename T, unsigned N>
class Grid final {
    static_assert(N > 1, "Grid dimension must be positive");

public:
    using value_type = T;
    using size_type = unsigned;

private:
    std::deque<Grid<T, N - 1>> data;

public:
    // сетка из сеток меньшей размерности
    template <typename... Args>
    Grid(size_type size, const Args&... args)
        : data(size, Grid<T, N - 1>(args...)) {
        static_assert(sizeof...(Args) == N - 1 || sizeof...(Args) == N,
                      "Wrong number of arguments");
    }

    template <typename... Args>
    T operator()(size_type idx, Args... args) const {
        static_assert(sizeof...(Args) == N - 1, "Wrong number of indices");
        return data[idx](args...);
    }

    template <typename... Args>
    T& operator()(size_type idx, Args... args) {
        static_assert(sizeof...(Args) == N - 1, "Wrong number of indices");
        return data[idx](args...);
    }

    Grid<T, N - 1> operator[](size_type idx) const { return data[idx]; }
    Grid<T, N - 1>& operator[](size_type idx) { return data[idx]; }

    Grid& operator=(const T& t) {
        for (auto& row : data) row = t;
        return *this;
    }
};

// одномерная сетка
template <typename T>
class Grid<T, 1> final {
public:
    using value_type = T;
    using size_type = unsigned;

private:
    std::deque<T> data;

public:
    Grid(size_type size) : data(size) {}
    Grid(size_type size, const T& t) : data(size, t) {}

    T operator()(size_type idx) const { return data[idx]; }
    T& operator()(size_type idx) { return data[idx]; }

    T operator[](size_type idx) const { return data[idx]; }
    T& operator[](size_type idx) { return data[idx]; }

    Grid& operator=(const T& t) {
        for (auto& value : data) value = t;
        return *this;
    }
};

// тип без конструктора по умолчанию
struct Value {
    int value;
    Value(int value) : value(value) {}
};

int main() {
    const Grid<float, 3> g3(2, 3, 4, 1.0f);
    assert(g3(1, 1, 1) == 1.0f);

    Grid<float, 2> g2(2, 5, 2.0f);
    assert(g2(1, 1) == 2.0f);
    g2 = g3[1];
    assert(g2(1, 1) == 1.0f);
    g2[1][1] = 3.0f;
    assert(g2(1, 1) == 3.0f);
    assert(g3(1, 1, 1) == 1.0f);

    Grid<float, 2> copy = g2;
    copy(0, 0) = 4.0f;
    assert(g2(0, 0) == 1.0f);
    Grid<float, 2> moved = std::move(copy);
    assert(moved(0, 0) == 4.0f);
    copy = g2;
    moved = std::move(copy);
    assert(moved(1, 1) == 3.0f);

    Grid<int, 4> g4(2, 3, 4, 5, 0);
    g4[1][2][3][4] = 7;
    assert(g4(1, 2, 3, 4) == 7);

    Grid<int, 1> line(3, 2);
    line[1] = 5;
    const Grid<int, 1> const_line = line;
    assert(const_line[1] == 5);
    assert(const_line(0) == 2);

    Grid<int, 2> zeros(2, 3);
    zeros = 0;
    assert(zeros[1][2] == 0);

    Grid<Value, 3> values(2, 3, 4, Value(7));
    Grid<Value, 3> values_copy = values;
    values_copy[0][0][0] = Value(8);
    assert(values(0, 0, 0).value == 7);
    assert(values_copy(0, 0, 0).value == 8);

    std::cout << "Tests OK\n";
    return 0;
}
