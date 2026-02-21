#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

// -------------------------- 1) MatrixView 定义（核心产出） --------------------------

typedef enum {
    LAYOUT_ROW_MAJOR = 0,
    LAYOUT_COL_MAJOR = 1
} MatrixLayout;

// 一个最小二维矩阵“视图”：不拥有内存，只描述如何解释这块内存
typedef struct {
    float* ptr;         // 指向数据的指针（可以是 host 或 device，但本结构不关心）
    int rows;           // 逻辑行数
    int cols;           // 逻辑列数
    int ld;             // leading dimension（主维度/跨步）
    MatrixLayout layout;// 行主序 or 列主序
} MatrixView;

// 构造：Row-major view（紧凑时 ld = cols）
static inline MatrixView MakeRowMajor(float* ptr, int rows, int cols) {
    MatrixView v;
    v.ptr = ptr;
    v.rows = rows;
    v.cols = cols;
    v.ld = cols;               // 紧凑 row-major：每行 cols 个元素
    v.layout = LAYOUT_ROW_MAJOR;
    return v;
}

// 构造：Col-major view（紧凑时 ld = rows）
static inline MatrixView MakeColMajor(float* ptr, int rows, int cols) {
    MatrixView v;
    v.ptr = ptr;
    v.rows = rows;
    v.cols = cols;
    v.ld = rows;               // 紧凑 col-major：每列 rows 个元素
    v.layout = LAYOUT_COL_MAJOR;
    return v;
}

// 判断：这个 view 是否“紧凑连续”（可以安全 reshape 的前提）
static inline bool IsContiguous(MatrixView v) {
    if (v.layout == LAYOUT_ROW_MAJOR) {
        return v.ld == v.cols;
    } else {
        return v.ld == v.rows;
    }
}

// 视图转置：不搬数据，只改变“解释方式”
// 关键点：transpose 以后 rows/cols 对调；layout 也对调；ld 保持不变
static inline MatrixView TransposeView(MatrixView v) {
    MatrixView t;
    t.ptr = v.ptr;
    t.rows = v.cols;
    t.cols = v.rows;
    t.ld = v.ld;
    t.layout = (v.layout == LAYOUT_ROW_MAJOR) ? LAYOUT_COL_MAJOR : LAYOUT_ROW_MAJOR;
    return t;
}

// reshape（仅当 contiguous 时才允许）：把同一块连续内存重解释成 new_rows×new_cols
static inline MatrixView Reshape2D(MatrixView v, int new_rows, int new_cols) {
    if (!IsContiguous(v)) {
        fprintf(stderr, "Reshape2D 失败：该 view 不是连续紧凑布局，禁止 reshape\n");
        exit(EXIT_FAILURE);
    }
    if (v.rows * v.cols != new_rows * new_cols) {
        fprintf(stderr, "Reshape2D 失败：元素总数不一致\n");
        exit(EXIT_FAILURE);
    }
    MatrixView r;
    r.ptr = v.ptr;
    r.rows = new_rows;
    r.cols = new_cols;
    r.layout = v.layout;
    r.ld = (v.layout == LAYOUT_ROW_MAJOR) ? new_cols : new_rows;
    return r;
}

// -------------------------- 2) 仅用于调试：打印 host 矩阵 --------------------------
// 注意：这个函数假设 ptr 指向 host 内存（CPU），不要拿 device 指针来调用它。
static void PrintHostMatrix(MatrixView v, const char* name) {
    printf("%s: rows=%d cols=%d ld=%d layout=%s\n",
           name, v.rows, v.cols, v.ld,
           (v.layout == LAYOUT_ROW_MAJOR) ? "ROW_MAJOR" : "COL_MAJOR");

    for (int i = 0; i < v.rows; ++i) {
        for (int j = 0; j < v.cols; ++j) {
            float val;
            if (v.layout == LAYOUT_ROW_MAJOR) {
                val = v.ptr[i * v.ld + j];
            } else {
                val = v.ptr[i + j * v.ld];
            }
            printf("%.1f ", val);
        }
        printf("\n");
    }
    printf("\n");
}

// -------------------------- 3) main：用一个小例子验证“view 转置不搬数据” --------------------------
int main() {
    // 我们构造一个 2×3 的矩阵 A（按 row-major 存）
    // A = [[1,2,3],
    //      [4,5,6]]
    float h_A[] = {1,2,3, 4,5,6};

    // 1) row-major view：正常看
    MatrixView A_rm = MakeRowMajor(h_A, 2, 3);
    PrintHostMatrix(A_rm, "A_rm（row-major 视角）");

    // 2) transpose view：不搬数据，只换解释方式
    MatrixView A_T_view = TransposeView(A_rm);
    PrintHostMatrix(A_T_view, "A_T_view（转置 view，不拷贝）");

    // 3) “将错就错”现象：把 row-major 内存当成 col-major 看，就等价于转置
    //    这正是 Lesson2 里用的 trick
    MatrixView A_as_col = MakeColMajor(h_A, 3, 2); // 注意：维度写成 3×2
    PrintHostMatrix(A_as_col, "A_as_col（把同一块内存当 col-major 解释）");

    // 你会观察到：
    // A_T_view 和 A_as_col 打印出来是一样的（都是 A^T）
    return 0;
}