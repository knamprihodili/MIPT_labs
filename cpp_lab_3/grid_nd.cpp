#include <cassert>
#include <new>
#include <utility>

template <typename T, unsigned N>
class Grid final {
public:
    using value_type = T;
    using size_type = unsigned;

private:
    using subgrid_type = Grid<T, N - 1>;

    subgrid_type* data;
    size_type size;

    void clear() {
        if (!data) return;
        for (size_type i = 0; i < size; ++i) {
            data[i].~subgrid_type();
        }
        ::operator delete(data);
        data = nullptr;
        size = 0;
    }

public:
    template <typename... Args>
    Grid(size_type size, Args const&... args) : data(nullptr), size(size) {
        if (size > 0) {
            data = static_cast<subgrid_type*>(::operator new(sizeof(subgrid_type) * size));
            for (size_type i = 0; i < size; ++i) {
                new (data + i) subgrid_type(args...);
            }
        }
    }

    Grid(Grid<T, N> const &other) : data(nullptr), size(other.size) {
        if (size > 0) {
            data = static_cast<subgrid_type*>(::operator new(sizeof(subgrid_type) * size));
            for (size_type i = 0; i < size; ++i) {
                new (data + i) subgrid_type(other.data[i]);
            }
        }
    }

    Grid<T, N>& operator=(Grid<T, N> const &other) {
        if (this == &other) return *this;
        Grid<T, N> tmp(other);
        std::swap(data, tmp.data);
        std::swap(size, tmp.size);
        return *this;
    }

    Grid(Grid<T, N>&& other) noexcept : data(other.data), size(other.size) {
        other.data = nullptr;
        other.size = 0;
    }

    Grid<T, N>& operator=(Grid<T, N>&& other) noexcept {
        if (this == &other) return *this;
        clear();
        data = other.data;
        size = other.size;
        other.data = nullptr;
        other.size = 0;
        return *this;
    }

    ~Grid() {
        clear();
    }

    template <typename... Args>
    T operator()(size_type idx, Args... args) const {
        return data[idx](args...);
    }

    template <typename... Args>
    T& operator()(size_type idx, Args... args) {
        return data[idx](args...);
    }

    subgrid_type operator[](size_type idx) const {
        return data[idx];
    }

    subgrid_type& operator[](size_type idx) {
        return data[idx];
    }

    Grid<T, N>& operator=(T const &t) {
        for (size_type i = 0; i < size; ++i) {
            data[i] = t;
        }
        return *this;
    }

    size_type get_size() const { return size; }
};

template <typename T>
class Grid<T, 1> final {
public:
    using value_type = T;
    using size_type = unsigned;

private:
    T* data;
    size_type size;

    void clear() {
        if (!data) return;
        for (size_type i = 0; i < size; ++i) {
            data[i].~T();
        }
        ::operator delete(data);
        data = nullptr;
        size = 0;
    }

public:
    Grid(size_type size) : data(nullptr), size(size) {
        if (size > 0) {
            data = static_cast<T*>(::operator new(sizeof(T) * size));
            for (size_type i = 0; i < size; ++i) {
                new (data + i) T();
            }
        }
    }

    Grid(size_type size, T const &t) : data(nullptr), size(size) {
        if (size > 0) {
            data = static_cast<T*>(::operator new(sizeof(T) * size));
            for (size_type i = 0; i < size; ++i) {
                new (data + i) T(t);
            }
        }
    }

    Grid(Grid<T, 1> const &other) : data(nullptr), size(other.size) {
        if (size > 0) {
            data = static_cast<T*>(::operator new(sizeof(T) * size));
            for (size_type i = 0; i < size; ++i) {
                new (data + i) T(other.data[i]);
            }
        }
    }

    Grid<T, 1>& operator=(Grid<T, 1> const &other) {
        if (this == &other) return *this;
        Grid<T, 1> tmp(other);
        std::swap(data, tmp.data);
        std::swap(size, tmp.size);
        return *this;
    }

    Grid(Grid<T, 1>&& other) noexcept : data(other.data), size(other.size) {
        other.data = nullptr;
        other.size = 0;
    }

    Grid<T, 1>& operator=(Grid<T, 1>&& other) noexcept {
        if (this == &other) return *this;
        clear();
        data = other.data;
        size = other.size;
        other.data = nullptr;
        other.size = 0;
        return *this;
    }

    ~Grid() {
        clear();
    }

    T operator()(size_type idx) const {
        return data[idx];
    }

    T& operator()(size_type idx) {
        return data[idx];
    }

    T operator[](size_type idx) const {
        return data[idx];
    }

    T& operator[](size_type idx) {
        return data[idx];
    }

    Grid<T, 1>& operator=(T const &t) {
        for (size_type i = 0; i < size; ++i) {
            data[i] = t;
        }
        return *this;
    }

    size_type get_size() const { return size; }
};

struct NoDefault {
    int x;
    NoDefault(int x) : x(x) {}
};

int main() {
    Grid<float, 3> const g3(2, 3, 4, 1.0f);
    assert(1.0f == g3(1, 1, 1));

    Grid<float, 2> g2(2, 5, 2.0f);
    assert(2.0f == g2(1, 1));

    g2 = g3[1];
    assert(1.0f == g2(1, 1));

    g2[1][1] = 3.0f;
    assert(3.0f == g2(1, 1));
    assert(1.0f == g3(1, 1, 1));

    Grid<float, 2> g2_copy = g2;
    g2_copy(0, 0) = 4.0f;
    assert(1.0f == g2(0, 0));

    Grid<float, 2> g2_moved = std::move(g2_copy);
    assert(4.0f == g2_moved(0, 0));
    assert(0 == g2_copy.get_size());

    g2_copy = g2;
    g2_moved = std::move(g2_copy);
    assert(3.0f == g2_moved(1, 1));

    Grid<int, 4> g4(2, 3, 4, 5, 0);
    g4[1][2][3][4] = 7;
    assert(7 == g4(1, 2, 3, 4));

    Grid<int, 1> line(3, 2);
    line[1] = 5;
    Grid<int, 1> const cline = line;
    assert(5 == cline[1]);
    assert(2 == cline(0));

    Grid<int, 2> def(2, 3);
    def = 9;
    assert(9 == def[1][2]);

    Grid<NoDefault, 3> nd(2, 3, 4, NoDefault(7));
    Grid<NoDefault, 3> nd2 = nd;
    nd2[0][0][0] = NoDefault(8);
    assert(7 == nd(0, 0, 0).x);
    assert(8 == nd2(0, 0, 0).x);

    return 0;
}