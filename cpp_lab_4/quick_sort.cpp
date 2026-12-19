#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cassert>

template <typename T>
struct Comparator {
    virtual bool operator()(T const &, T const &) const = 0;
    virtual ~Comparator() = default;
};

struct IntComparator final : Comparator<int> {
    bool operator()(int const &lha, int const &rha) const override {
        return lha < rha;
    }
};

struct IntReverseComparator final : Comparator<int> {
    bool operator()(int const &lha, int const &rha) const override {
        return lha > rha;
    }
};

template <typename T>
void quick_sort(T *arr, int n, Comparator<T> const &comp) {
    if (!arr || n <= 1) {
        return;
    }

    T pivot = arr[n / 2];
    int left = 0;
    int right = n - 1;

    while (left <= right) {
        while (comp(arr[left], pivot)) {
            ++left;
        }
        while (comp(pivot, arr[right])) {
            --right;
        }
        if (left <= right) {
            std::swap(arr[left], arr[right]);
            ++left;
            --right;
        }
    }

    if (right > 0) {
        quick_sort(arr, right + 1, comp);
    }
    if (left < n - 1) {
        quick_sort(arr + left, n - left, comp);
    }
}

struct StringComparator final : Comparator<std::string> {
    bool operator()(std::string const &lha, std::string const &rha) const override {
        return lha < rha;
    }
};

struct Student {
    int grade;
    std::string name;
};

struct StudentComparator final : Comparator<Student> {
    bool operator()(Student const &lha, Student const &rha) const override {
        if (lha.grade != rha.grade) {
            return lha.grade < rha.grade;
        }
        return lha.name < rha.name;
    }
};

void check_int_array(std::vector<int> a, Comparator<int> const &comp) {
    std::vector<int> expected = a;
    std::sort(expected.begin(), expected.end(), [&comp](int x, int y) {
        return comp(x, y);
    });

    quick_sort(a.data(), a.size(), comp);
    assert(a == expected);
}

int main() {
    IntComparator asc;
    IntReverseComparator desc;

    // Краевые случаи
    quick_sort<int>(nullptr, 0, asc);
    check_int_array({}, asc);
    check_int_array({42}, asc);
    check_int_array({2, 1}, asc);
    check_int_array({1, 2, 3, 4, 5}, asc);
    check_int_array({5, 4, 3, 2, 1}, asc);

    // Повторы и отрицательные числа
    check_int_array({3, -2, 7, 3, 0, -2, 1, 7}, asc);
    check_int_array({3, -2, 7, 3, 0, -2, 1, 7}, desc);
    check_int_array(std::vector<int>(100, 5), asc);

    // Массив побольше с перемешанными значениями
    std::vector<int> big(500);
    for (int i = 0; i < 500; ++i) {
        big[i] = (i * 37 + 13) % 97 - 48;
    }
    check_int_array(big, asc);
    check_int_array(big, desc);

    // Строки
    StringComparator str_cmp;
    std::string words[] = {"car", "house", "book", "book", "table"};
    quick_sort(words, 5, str_cmp);
    assert(words[0] == "book");
    assert(words[1] == "book");
    assert(words[2] == "car");
    assert(words[3] == "house");
    assert(words[4] == "table");

    // Пользовательская структура
    StudentComparator st_cmp;
    Student group[] = {{4, "Ivan"}, {5, "Anna"}, {4, "Boris"}, {3, "Olga"}};
    quick_sort(group, 4, st_cmp);
    assert(group[0].grade == 3 && group[0].name == "Olga");
    assert(group[1].grade == 4 && group[1].name == "Boris");
    assert(group[2].grade == 4 && group[2].name == "Ivan");
    assert(group[3].grade == 5 && group[3].name == "Anna");

    std::cout << "quick_sort tests passed\n";
    return 0;
}