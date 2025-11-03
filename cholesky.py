import time
import torch

def blocked_cholesky(A, k, b):
    n = A.shape[0]
    L = torch.zeros_like(A, device=A.device)
    A = A.clone()  # 不修改原矩阵

    # 用于统计trsm和gemm的gflops
    trsm_gflops_sum = 0.0
    trsm_count = 0
    gemm_gflops_sum = 0.0
    gemm_count = 0
    tail_gemm_gflops_sum = 0.0
    tail_gemm_count = 0

    for i in range(0, n, k):
        # current end of k-block
        i_end = min(i + k, n)

        for j in range(i, i_end, b):
            # current end of b-block
            j_end = min(j + b, i_end)
            # A11
            A11 = A[j:j_end, j:j_end]
            # A21
            A21 = A[j_end:n, j:j_end]
            # next end of b-block
            jb_end = min(j_end + b, i_end)

            # A22up
            A22up = A[j_end:jb_end, j_end:jb_end]
            # A22down
            A22down = A[jb_end:n, j_end:jb_end]

            # L11 = potf2(A11)
            L11 = torch.linalg.cholesky(A11)
            L[j:j_end, j:j_end] = L11

            # L21 = trsm(L11, A21)
            if A21.numel() > 0:
                # 计时第35行trsm操作
                # t_trsm_start = time.perf_counter()
                L21 = torch.linalg.solve_triangular(L11, A21.T, upper=False, left=True).T
                # if torch.cuda.is_available():
                #     torch.cuda.synchronize()
                # t_trsm = time.perf_counter() - t_trsm_start
                # # 计算Gflops（trsm约为2*m*k*k，其中m=A21.shape[0], k=A21.shape[1]）
                # m_trsm = A21.shape[0]
                # k_trsm = A21.shape[1]
                # flops_trsm = 2 * m_trsm * k_trsm * k_trsm
                # gflops_trsm = flops_trsm / (t_trsm * 1e9) if t_trsm > 0 else 0
                # trsm_gflops_sum += gflops_trsm
                # trsm_count += 1
                L[j_end:n, j:j_end] = L21
                # print("L21:", L21)

                # A22 = gemm(L21, A22)
                if jb_end <= i_end and A22up.numel() > 0:
                    # 计时第40行矩阵乘法
                    # t_mm_start = time.perf_counter()
                    A[j_end:n, j_end:jb_end] -= L[j_end:n, i:j_end] @ L[j_end:jb_end, i:j_end].T
                    # if torch.cuda.is_available():
                    #     torch.cuda.synchronize()
                    # t_mm = time.perf_counter() - t_mm_start
                    # # 计算Gflops
                    # m1 = n - j_end
                    # n1 = jb_end - j_end
                    # k1 = j_end - i
                    # flops1 = 2 * m1 * n1 * k1
                    # gflops1 = flops1 / (t_mm * 1e9) if t_mm > 0 else 0
                    # gemm_gflops_sum += gflops1
                    # gemm_count += 1
                #     print("next A11", A[j_end:jb_end, j_end:jb_end])
                # else:
                #     print("skip updating A22")

        
        # tailing block
        # next end of k-block
        i_k_end = min(i_end + k, n)
        # A2up
        A2up = A[i_end:i_k_end, i_end:i_k_end]
        # L2up
        L2up = L[i_end:i_k_end, :i_end]

        if i_k_end <= n and A2up.numel() > 0 and L2up.numel() > 0:
            # 计时第88行gemm
            # t_tail_gemm_start = time.perf_counter()
            A[i_end:n, i_end:i_k_end] -= L[i_end:n, :i_end] @ L[i_end:i_k_end, :i_end].T
            # if torch.cuda.is_available():
            #     torch.cuda.synchronize()
            # t_tail_gemm = time.perf_counter() - t_tail_gemm_start
            # m2 = n - i_end
            # n2 = i_k_end - i_end
            # k2 = i_end
            # flops2 = 2 * m2 * n2 * k2
            # gflops2 = flops2 / (t_tail_gemm * 1e9) if t_tail_gemm > 0 else 0
            # tail_gemm_gflops_sum += gflops2
            # tail_gemm_count += 1
        #     print("dealing with tailing block, rows:", i_end, "to", i_k_end)
        # else:
        #     print("skip updating tailing block")

    # 输出平均Gflops
    # if trsm_count > 0:
    #     print(f"trsm 平均Gflops: {trsm_gflops_sum / trsm_count:.2f}")
    # if gemm_count > 0:
    #     print(f"gemm 平均Gflops: {gemm_gflops_sum / gemm_count:.2f}")
    # if tail_gemm_count > 0:
    #     print(f"tail_gemm 平均Gflops: {tail_gemm_gflops_sum / tail_gemm_count:.2f}")
    return L

# ...existing code...

# ...existing code...

if __name__ == "__main__":

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    n = 8192
    k = 4096
    b = 1024
    flops = (1/3) * n**3

    # 单位阵测试
    print(f"\n==== 单位阵测试 n={n}, k={k}, b={b} ====")
    A_eye = torch.eye(n, device=device)
    start = time.perf_counter()
    L2 = torch.linalg.cholesky(A_eye)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.perf_counter() - start
    err2 = torch.norm(A_eye - L2 @ L2.T).item()
    gflops2 = flops / (t2 * 1e9)
    print(f"torch.linalg.cholesky: {t2:.4f}s, 误差: {err2:.2e}, Gflops: {gflops2:.2f}")

    start = time.perf_counter()
    L1 = blocked_cholesky(A_eye, k=k, b=b)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter() - start
    err1 = torch.norm(A_eye - L1 @ L1.T).item()
    gflops1 = flops / (t1 * 1e9)
    print(f"blocked_cholesky: {t1:.4f}s, 误差: {err1:.2e}, Gflops: {gflops1:.2f}")
    rel_speedup = gflops1 / gflops2 if gflops2 > 0 else float('inf')
    print(f"提升倍数: {rel_speedup:.2f}")

    # 随机SPD矩阵测试
    print(f"\n==== 随机SPD矩阵测试 n={n}, k={k}, b={b} ====")
    torch.manual_seed(42)
    A_rand = torch.randn(n, n, device=device)
    A_spd = A_rand @ A_rand.T + n * torch.eye(n, device=device)
    start = time.perf_counter()
    L2 = torch.linalg.cholesky(A_spd)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.perf_counter() - start
    err2 = torch.norm(A_spd - L2 @ L2.T).item()
    gflops2 = flops / (t2 * 1e9)
    print(f"torch.linalg.cholesky: {t2:.4f}s, 误差: {err2:.2e}, Gflops: {gflops2:.2f}")

    start = time.perf_counter()
    L1 = blocked_cholesky(A_spd, k=k, b=b)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter() - start
    err1 = torch.norm(A_spd - L1 @ L1.T).item()
    gflops1 = flops / (t1 * 1e9)
    print(f"blocked_cholesky: {t1:.4f}s, 误差: {err1:.2e}, Gflops: {gflops1:.2f}")
    rel_speedup = gflops1 / gflops2 if gflops2 > 0 else float('inf')
    print(f"提升倍数: {rel_speedup:.2f}")