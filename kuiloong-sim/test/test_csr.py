from VEU.VEU import CSR

def test_csr():
    # 测试CSR类的初始化和重置
    csr0 = CSR()
    csr1 = CSR(
        status =12 ,
        raddr1 =3 ,
        raddr2 =4 ,
        waddr =5 ,
        config =6 ,
        vlen =1 ,
        mask =2 ,
        debug =3 ,
    )
    print(csr0)
    print(csr1)
    csr1.reset()
    print(csr0)
    print(csr1)
    assert csr0 == csr1