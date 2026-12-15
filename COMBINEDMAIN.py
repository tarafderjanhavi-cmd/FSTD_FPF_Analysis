import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

# =============================================================================
# GLOBAL CACHE to store data
# =============================================================================
_CACHE = {}

# =============================================================================
# FEA FUNCTIONS
# =============================================================================
def TWOPTGAUSSINTEGRATION(m, n, nq):
    if nq == 2:
        zi = -0.577350269189626 if m == 1 else 0.577350269189626
        hi = 1.0
        eta = -0.577350269189626 if n == 1 else 0.577350269189626
        hj = 1.0
    else:
        if m == 1: zi, hi = -0.774596669241483, 0.555555555555556
        elif m == 2: zi, hi = 0.0, 0.888888888888889
        else: zi, hi = 0.774596669241483, 0.555555555555556
        if n == 1: eta, hj = -0.774596669241483, 0.555555555555556
        elif n == 2: eta, hj = 0.0, 0.888888888888889
        else: eta, hj = 0.774596669241483, 0.555555555555556
    return zi, eta, hi, hj

def SHAPEfnPLATE(zi, zx, eta, zy, ig, node):
    sfd, sfdz, sfde = np.zeros((node, 1)), np.zeros((node, 1)), np.zeros((node, 1))
    sfdr, sfdzr, sfder = np.zeros((node, 1)), np.zeros((node, 1)), np.zeros((node, 1))
    sfdzz, sfdee, sfdze = np.zeros((node, 1)), np.zeros((node, 1)), np.zeros((node, 1))
    for ij in range(0, 8, 2):
        ziz, etaz = zi * zx[ij, 0], eta * zy[ij, 0]
        sfd[ij, 0] = (1.0 + ziz) * (1.0 + etaz) * (ziz + etaz - 1.0) / 4.0
        sfdz[ij, 0] = (1.0 + etaz) * zx[ij, 0] * (2.0 * ziz + etaz) / 4.0
        sfde[ij, 0] = (1.0 + ziz) * zy[ij, 0] * (2.0 * etaz + ziz) / 4.0
        sfdzz[ij, 0] = (1.0 + etaz) * zx[ij, 0] * zx[ij, 0] / 2.0
        sfdee[ij, 0] = (1.0 + ziz) * zy[ij, 0] * zy[ij, 0] / 2.0
        sfdze[ij, 0] = zx[ij, 0] * zy[ij, 0] * (2.0 * (ziz + etaz) + 1.0) / 4.0
        if ig == 2:
            sfdr[ij, 0] = (ziz * etaz + etaz / 3.0 + ziz / 3.0 - 1.0 / 3.0) / 4.0
            sfdzr[ij, 0] = (2.0 * ziz + etaz + 2.0 * ziz * etaz + 1.0 / 3.0) * zx[ij, 0] / 4.0
            sfder[ij, 0] = (2.0 * etaz + ziz + 2.0 * ziz * etaz + 1.0 / 3.0) * zy[ij, 0] / 4.0
    for ij in range(1, 8, 4):
        etaz = eta * zy[ij, 0]
        sfd[ij, 0] = (1.0 - zi * zi) * (1.0 + etaz) / 2.0
        sfdz[ij, 0] = -zi * (1.0 + etaz)
        sfde[ij, 0] = (1.0 - zi * zi) * zy[ij, 0] / 2.0
        sfdzz[ij, 0] = -(1.0 + etaz)
        sfdze[ij, 0] = -zi * zx[ij, 0] * zy[ij, 0] if ij == 1 else -zi * zx[ij-4, 0] * zy[ij, 0]
        if ig == 2:
            sfdr[ij, 0] = (1.0 + etaz) / 3.0
            sfdzr[ij, 0] = sfdz[ij, 0]
            sfder[ij, 0] = zy[ij, 0] / 3.0
            sfdzz[ij, 0] = -(1.0 + etaz)
            sfdze[ij, 0] = -zi * zy[ij, 0]
    for ij in range(3, 8, 4):
        ziz = zi * zx[ij, 0]
        sfd[ij, 0] = (1.0 + ziz) * (1.0 - eta * eta) / 2.0
        sfdz[ij, 0] = (1.0 - eta * eta) * zx[ij, 0] / 2.0
        sfde[ij, 0] = -eta * (1.0 + ziz)
        sfdee[ij, 0] = -(1.0 + ziz)
        sfdze[ij, 0] = -eta * zy[ij-2, 0] * zx[ij, 0]
        if ig == 2:
            sfdr[ij, 0] = (1.0 + ziz) / 3.0
            sfdzr[ij, 0] = zx[ij, 0] / 3.0
            sfder[ij, 0] = sfde[ij, 0]
            sfdee[ij, 0] = -(1.0 + ziz)
            sfdze[ij, 0] = -eta * zx[ij, 0]
    return sfd, sfdz, sfde, sfdr, sfdzr, sfder, sfdzz, sfdee, sfdze

def BMATRIX(nss, ElemntDof, Dof, xg, yg, ig, zi, eta, zx, zy, node):
    bb = np.zeros((nss, ElemntDof))
    dxz, dxe, dyz, dye = 0.0, 0.0, 0.0, 0.0
    sfd, sfdz, sfde, sfdr, sfdzr, sfder, sfdzz, sfdee, sfdze = SHAPEfnPLATE(zi, zx, eta, zy, ig, node)
    for ij in range(node):
        dxz += sfdz[ij, 0] * xg[ij, 0]
        dxe += sfde[ij, 0] * xg[ij, 0]
        dyz += sfdz[ij, 0] * yg[ij, 0]
        dye += sfde[ij, 0] * yg[ij, 0]
    zac = abs(dxz * dye - dyz * dxe)
    dxzi, dyzi, dxei, dyei = dye / zac, -dyz / zac, -dxe / zac, dxz / zac
    for ii in range(node):
        k = Dof * ii
        dnx = sfdz[ii, 0] * dxzi + sfde[ii, 0] * dyzi
        dny = sfdz[ii, 0] * dxei + sfde[ii, 0] * dyei
        bb[0, k], bb[1, k + 1], bb[2, k], bb[2, k + 1] = dnx, dny, dny, dnx
        bb[3, k + 3], bb[4, k + 4], bb[5, k + 3], bb[5, k + 4] = -dnx, -dny, -dny, -dnx
        bb[6, k + 2], bb[6, k + 3] = dnx, -sfd[ii, 0]
        bb[7, k + 2], bb[7, k + 4] = dny, -sfd[ii, 0]  
    return bb, zac, sfd, sfdz, sfde, sfdr, sfdzr, sfder, sfdzz, sfdee, sfdze

def MESHGENERATION(nx, ny, a, b, node, Dof):
    ElementNo = np.zeros((ny, nx))
    Elementnumbering = 0.0
    for ie in range(ny):
        for je in range(nx):
            ElementNo[ie, je] = Elementnumbering + 1.0
            Elementnumbering += 1.0
    m, n = 2 * nx + 1, 2 * ny + 1
    NodeNumbering = np.zeros((n, m))
    subelemnumbering = 0.0
    for i in range(1, n, 2):
        for j in range(1, m, 2):
            NodeNumbering[i, j] = subelemnumbering + 1.0
            subelemnumbering += 1.0
    subnumbering = 0.0
    for i in range(n):
        for j in range(m):
            if NodeNumbering[i, j] == 0:
                NodeNumbering[i, j] = subnumbering + 1.0
                subnumbering += 1.0
    subelemnumbering = 0.0
    for i in range(1, n, 2):
        for j in range(1, m, 2):
            NodeNumbering[i, j] = subelemnumbering
    TotalNoofNodes = int(np.max(NodeNumbering))
    ex1, ey1 = a / nx, b / ny
    xg, yg, zx, zy = np.zeros((node, 1)), np.zeros((node, 1)), np.zeros((node, 1)), np.zeros((node, 1))
    xg[:8, 0] = [0, ex1 / 2, ex1, ex1, ex1, ex1 / 2, 0, 0]
    yg[:8, 0] = [ey1, ey1, ey1, ey1 / 2, 0, 0, 0, ey1 / 2]
    zx[:8, 0] = [-1.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0]
    zy[:8, 0] = [1.0, 1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0]
    return NodeNumbering, TotalNoofNodes, ElementNo, xg, yg, zx, zy

# =============================================================================
# LOAD FUNCTIONS 
# =============================================================================
def GLOBALLOADMATRIX(loadtype, TotalDof, ElemntDof, node, nq, Dof, loadvalue, NodeNumbering, nelm, nss, xg, yg, zx, zy):
    LoadMatrix = np.zeros((TotalDof, 1))
    row_indices, col_indices = np.unravel_index(np.where(NodeNumbering.flatten('F') == 0)[0], NodeNumbering.shape, order='F')
    
    Elementwiseload = np.zeros((ElemntDof, 1))
    for it in range(node):
        for ii in range(1, nq + 1):
            for jj in range(1, nq + 1):
                zi, eta, hi, hj = TWOPTGAUSSINTEGRATION(ii, jj, nq)
                bb, zac, sfd, _, _, _, _, _, _, _, _ = BMATRIX(nss, ElemntDof, Dof, xg, yg, 1, zi, eta, zx, zy, node)
                Elementwiseload[it * Dof + 2, 0] += hi * hj * sfd[it, 0] * loadvalue * zac

    for ip in range(nelm):
        nxlocation, nylocation = row_indices[ip], col_indices[ip]
        gnode = [NodeNumbering[nxlocation - 1, nylocation - 1], NodeNumbering[nxlocation - 1, nylocation],
                 NodeNumbering[nxlocation - 1, nylocation + 1], NodeNumbering[nxlocation, nylocation + 1],
                 NodeNumbering[nxlocation + 1, nylocation + 1], NodeNumbering[nxlocation + 1, nylocation],
                 NodeNumbering[nxlocation + 1, nylocation - 1], NodeNumbering[nxlocation, nylocation - 1]]
        for mn in range(ElemntDof):
            xinode = int(np.ceil((mn + 1) / Dof))
            GlobalDofX = int(np.round((gnode[xinode - 1] - (xinode - (mn + 1) / Dof)) * Dof)) - 1
            LoadMatrix[GlobalDofX, 0] += Elementwiseload[mn, 0]
    return LoadMatrix

def SINELOAD(TotalNoofNodes, a, b, nx, ny, loadvalue, NodeNumbering, nelm, TotalDof, ElemntDof, node, nq, Dof, nss, xg, yg, zx, zy, Load_Direction, No_HalfSine_Pulse):
    GlobalElemNumbering = np.zeros((nelm, 3))
    Xdiv, Ydiv = a / (2 * ny), b / (2 * nx)
    row_indices, col_indices = np.unravel_index(np.where(NodeNumbering.flatten('F') == 0)[0], NodeNumbering.shape, order='F')
    for ik in range(nelm):
        GlobalElemNumbering[ik, 1] = row_indices[ik] * Xdiv
        GlobalElemNumbering[ik, 2] = col_indices[ik] * Ydiv

    SinLoadMatatElem = np.zeros((nelm, 1))
    for ik in range(nelm):
        if No_HalfSine_Pulse == 1:
            SinLoadMatatElem[ik, 0] = loadvalue * np.sin(np.pi * (GlobalElemNumbering[ik, 1] / a)) * np.sin(np.pi * (GlobalElemNumbering[ik, 2] / b))
        else:
            if Load_Direction == 1: SinLoadMatatElem[ik, 0] = np.abs(loadvalue * np.sin(np.pi * (GlobalElemNumbering[ik, 1] / (a / No_HalfSine_Pulse))))
            elif Load_Direction == 2: SinLoadMatatElem[ik, 0] = np.abs(loadvalue * np.sin(np.pi * (GlobalElemNumbering[ik, 2] / (b / No_HalfSine_Pulse))))
            elif Load_Direction == 3: SinLoadMatatElem[ik, 0] = np.abs(loadvalue * np.sin(np.pi * (GlobalElemNumbering[ik, 1] / (a / No_HalfSine_Pulse))) * np.sin(np.pi * (GlobalElemNumbering[ik, 2] / (b / No_HalfSine_Pulse))))

    SineLoadMatrix = np.zeros((TotalDof, 1))
    for ip in range(nelm):
        Elementwiseload = np.zeros((ElemntDof, 1))
        for it in range(node):
            for ii in range(1, nq + 1):
                for jj in range(1, nq + 1):
                    zi, eta, hi, hj = TWOPTGAUSSINTEGRATION(ii, jj, nq)
                    _, zac, sfd, _, _, _, _, _, _, _, _ = BMATRIX(nss, ElemntDof, Dof, xg, yg, 1, zi, eta, zx, zy, node)
                    Elementwiseload[it * Dof + 2, 0] += hi * hj * sfd[it, 0] * SinLoadMatatElem[ip, 0] * zac
                    
        nxlocation, nylocation = row_indices[ip], col_indices[ip]
        gnode = [NodeNumbering[nxlocation - 1, nylocation - 1], NodeNumbering[nxlocation - 1, nylocation],
                 NodeNumbering[nxlocation - 1, nylocation + 1], NodeNumbering[nxlocation, nylocation + 1],
                 NodeNumbering[nxlocation + 1, nylocation + 1], NodeNumbering[nxlocation + 1, nylocation],
                 NodeNumbering[nxlocation + 1, nylocation - 1], NodeNumbering[nxlocation, nylocation - 1]]

        for mn in range(ElemntDof):
            xinode = int(np.ceil((mn + 1) / Dof))
            GlobalDofX = int(np.round((gnode[xinode - 1] - (xinode - (mn + 1) / Dof)) * Dof)) - 1
            SineLoadMatrix[GlobalDofX, 0] += Elementwiseload[mn, 0]
    return SineLoadMatrix

def HYDROSTATICLOAD(TotalNoofNodes, a, b, nx, ny, loadvalue, NodeNumbering, nelm, TotalDof, ElemntDof, node, nq, Dof, nss, xg, yg, zx, zy, Load_Direction):
    GlobalElemNumbering = np.zeros((nelm, 3))
    Xdiv, Ydiv = a / (2 * ny), b / (2 * nx)
    row_indices, col_indices = np.unravel_index(np.where(NodeNumbering.flatten('F') == 0)[0], NodeNumbering.shape, order='F')

    for ik in range(nelm):
        GlobalElemNumbering[ik, 1] = row_indices[ik] * Xdiv
        GlobalElemNumbering[ik, 2] = col_indices[ik] * Ydiv

    TriLoadMatatElem = np.zeros((nelm, 1))
    for ik in range(nelm):
        if Load_Direction in [1, 2]:
            TriLoadMatatElem[ik, 0] = loadvalue * (GlobalElemNumbering[ik, 1] / a)
        elif Load_Direction == 3:
            TriLoadMatatElem[ik, 0] = loadvalue * (GlobalElemNumbering[ik, 1] / a) * (GlobalElemNumbering[ik, 2] / b)

    TriLoadMatrix = np.zeros((TotalDof, 1))
    for ip in range(nelm):
        Elementwiseload = np.zeros((ElemntDof, 1))
        for it in range(node):
            for ii in range(1, nq + 1):
                for jj in range(1, nq + 1):
                    zi_new, eta_new, hi_new, hj_new = TWOPTGAUSSINTEGRATION(ii, jj, nq)
                    _, zac, sfd, _, _, _, _, _, _, _, _ = BMATRIX(nss, ElemntDof, Dof, xg, yg, 1, zi_new, eta_new, zx, zy, node)
                    Elementwiseload[it * Dof + 2, 0] += hi_new * hj_new * sfd[it, 0] * TriLoadMatatElem[ip, 0] * zac

        nxlocation, nylocation = row_indices[ip], col_indices[ip]
        gnode = [NodeNumbering[nxlocation - 1, nylocation - 1], NodeNumbering[nxlocation - 1, nylocation],
                 NodeNumbering[nxlocation - 1, nylocation + 1], NodeNumbering[nxlocation, nylocation + 1],
                 NodeNumbering[nxlocation + 1, nylocation + 1], NodeNumbering[nxlocation + 1, nylocation],
                 NodeNumbering[nxlocation + 1, nylocation - 1], NodeNumbering[nxlocation, nylocation - 1]]

        for mn in range(ElemntDof):
            xinode = int(np.ceil((mn + 1) / Dof))
            GlobalDofX = int(np.round((gnode[xinode - 1] - (xinode - (mn + 1) / Dof)) * Dof)) - 1
            TriLoadMatrix[GlobalDofX, 0] += Elementwiseload[mn, 0]

    return TriLoadMatrix

def PATCHLOAD(NodeNumbering, No_Patch, x0, y0, X_length, Y_length, ElementNo, Load_Intencity, node, nq, Dof, ElemntDof, nss, xg, yg, zx, zy, a, b, nx, ny, nelm, TotalDof):
    LoadMatrix = np.zeros((TotalDof, 1))
    Xdiv, Ydiv = a / (2 * ny), b / (2 * nx)
    row_indices, col_indices = np.unravel_index(np.where(NodeNumbering.flatten('F') == 0)[0], NodeNumbering.shape, order='F')
    
    GlobalElemNumbering = np.zeros((nelm, 3))
    for ikk in range(nelm):
        GlobalElemNumbering[ikk, 1] = row_indices[ikk] * Xdiv
        GlobalElemNumbering[ikk, 2] = col_indices[ikk] * Ydiv
        
    for mt in range(No_Patch):
        X_L, Y_L = X_length[mt, 0], Y_length[mt, 0]
        X_side_no_elems = int(np.ceil(X_L / (2 * Xdiv)))
        Y_side_no_elems = int(np.ceil(Y_L / (2 * Ydiv)))
        Nos_elem_undr_load = X_side_no_elems * Y_side_no_elems

        dist = (GlobalElemNumbering[:, 1] - x0[mt, 0])**2 + (GlobalElemNumbering[:, 2] - y0[mt, 0])**2
        Elem1_idx = np.argmin(dist)

        Load_val = Load_Intencity[mt, 0] * X_L * Y_L
        New_Load_Intencty = (Load_val / Nos_elem_undr_load) / (4 * Xdiv * Ydiv)
        
        coords = np.argwhere(ElementNo == Elem1_idx + 1)
        i0, j0 = coords[0]

        Elemno_mat = []
        for ab in range(Y_side_no_elems):
            for ba in range(X_side_no_elems):
                row = min(i0 + ab, ny - 1)
                col = min(j0 + ba, nx - 1)
                Elemno_mat.append(ElementNo[row, col])

        for Elem_no in Elemno_mat:
            Elem_no = int(Elem_no)
            Elementwiseload = np.zeros((ElemntDof, 1))
            for it in range(node):
                for ii in range(1, nq + 1):
                    for jj in range(1, nq + 1):
                        zi_new, eta_new, hi_new, hj_new = TWOPTGAUSSINTEGRATION(ii, jj, nq)
                        _, zac, sfd, _, _, _, _, _, _, _, _ = BMATRIX(nss, ElemntDof, Dof, xg, yg, 1, zi_new, eta_new, zx, zy, node)
                        Elementwiseload[it * Dof + 2, 0] += hi_new * hj_new * sfd[it, 0] * New_Load_Intencty * zac
            
            nxlocation, nylocation = row_indices[Elem_no - 1], col_indices[Elem_no - 1]
            gnode = [NodeNumbering[nxlocation - 1, nylocation - 1], NodeNumbering[nxlocation - 1, nylocation],
                     NodeNumbering[nxlocation - 1, nylocation + 1], NodeNumbering[nxlocation, nylocation + 1],
                     NodeNumbering[nxlocation + 1, nylocation + 1], NodeNumbering[nxlocation + 1, nylocation],
                     NodeNumbering[nxlocation + 1, nylocation - 1], NodeNumbering[nxlocation, nylocation - 1]]

            for mn in range(ElemntDof):
                xinode = int(np.ceil((mn + 1) / Dof))
                GlobalDofX = int(np.round((gnode[xinode - 1] - (xinode - (mn + 1) / Dof)) * Dof)) - 1
                LoadMatrix[GlobalDofX, 0] += Elementwiseload[mn, 0]
                
    return LoadMatrix

# =============================================================================
# INITIALIZATION (CACHE)
# =============================================================================
def initialize_cache():
    if "INITIALIZED" in _CACHE:
        return
    
    file1 = np.loadtxt('inputfile1.txt')
    file2 = np.loadtxt('inputfile2.txt')
    
    nl, nss, nq = int(file1[0, 0]), int(file1[0, 2]), int(file1[0, 3])
    a, b = file1[1, 0], file1[1, 1]
    loadtype, Load_Direction, No_HalfSine_Pulse = int(file1[2, 1]), int(file1[2, 2]), int(file1[2, 3])
    nbon = [int(file1[3, i]) for i in range(4)]
    ny, nx, node, Dof = map(int, file1[4, 0:4])
    ElemntDof, nelm = node * Dof, nx * ny

    # Properties & Strength Parameters
    e1, e2 = np.zeros((nl, 1)), np.zeros((nl, 1))
    pr12, pr13, pr23 = np.zeros((nl, 1)), np.zeros((nl, 1)), np.zeros((nl, 1))
    g12, g23, g13 = np.zeros((nl, 1)), np.zeros((nl, 1)), np.zeros((nl, 1))
    Xt, Xc, Yt, Yc, R, S, T = (np.zeros((nl, 1)) for _ in range(7))
    tl, alfa = np.zeros((nl, 1)), np.zeros((nl, 1))

    for i in range(nl):
        e1[i, 0], e2[i, 0], pr12[i, 0], pr13[i, 0], pr23[i, 0] = file2[i, 0:5]
        g12[i, 0], g23[i, 0], g13[i, 0] = file2[i, 5:8]
        tl[i, 0] = file2[i, 8]
        alfa[i, 0] = file2[i, 9]
        Xt[i, 0], Xc[i, 0], Yt[i, 0], Yc[i, 0], R[i, 0], S[i, 0], T[i, 0] = file2[i, 10:17]

    NodeNumbering, TotalNoofNodes, ElementNo, xg, yg, zx, zy = MESHGENERATION(nx, ny, a, b, node, Dof)
    TotalDof = TotalNoofNodes * Dof

    if loadtype == 0:
        UnitLoadMatrix = GLOBALLOADMATRIX(0, TotalDof, ElemntDof, node, nq, Dof, 1.0, NodeNumbering, nelm, nss, xg, yg, zx, zy)
    elif loadtype == 4:
        UnitLoadMatrix = SINELOAD(TotalNoofNodes, a, b, nx, ny, 1.0, NodeNumbering, nelm, TotalDof, ElemntDof, node, nq, Dof, nss, xg, yg, zx, zy, Load_Direction, No_HalfSine_Pulse)
    elif loadtype == 3:
        UnitLoadMatrix = HYDROSTATICLOAD(TotalNoofNodes, a, b, nx, ny, 1.0, NodeNumbering, nelm, TotalDof, ElemntDof, node, nq, Dof, nss, xg, yg, zx, zy, Load_Direction)
    elif loadtype == 2:
        try:
            file3 = np.loadtxt('inputfile3.txt')
            No_Patch = int(file3[0, 0])
            loadvalue_patch = np.zeros((No_Patch, 1))
            x0, y0 = np.zeros((No_Patch, 1)), np.zeros((No_Patch, 1))
            X_length, Y_length = np.zeros((No_Patch, 1)), np.zeros((No_Patch, 1))
            if No_Patch > 0:
                for mt in range(No_Patch):
                    loadvalue_patch[mt, 0] = 1.0 
                    x0[mt, 0]        = file3[mt + 1, 1]
                    y0[mt, 0]        = file3[mt + 1, 2]
                    X_length[mt, 0]  = file3[mt + 1, 3]
                    Y_length[mt, 0]  = file3[mt + 1, 4]
            UnitLoadMatrix = PATCHLOAD(NodeNumbering, No_Patch, x0, y0, X_length, Y_length, ElementNo, loadvalue_patch, node, nq, Dof, ElemntDof, nss, xg, yg, zx, zy, a, b, nx, ny, nelm, TotalDof)
        except Exception as e:
            print("Error loading PATCHLOAD from inputfile3.txt", e)
            UnitLoadMatrix = GLOBALLOADMATRIX(0, TotalDof, ElemntDof, node, nq, Dof, 1.0, NodeNumbering, nelm, nss, xg, yg, zx, zy)
    else:
        UnitLoadMatrix = GLOBALLOADMATRIX(0, TotalDof, ElemntDof, node, nq, Dof, 1.0, NodeNumbering, nelm, nss, xg, yg, zx, zy)

    boundary_ranges = {
        1: (0, 2 * nx + 1),
        2: (2 * nx + 1, 2 * (nx + ny) + 2),
        3: (2 * (nx + ny) + 2, 4 * nx + 2 * ny + 3),
        4: (4 * nx + 2 * ny + 3, int(2 * (2 * nx + 1) + 2 * (2 * ny + 1)))
    }

    Boundarynodes = np.zeros((int(2 * (2 * nx + 1) + 2 * (2 * ny + 1)), 1), dtype=int)
    for i in range(2 * nx + 1): Boundarynodes[i, 0] = NodeNumbering[0, i]
    for il in range(2 * ny + 1): Boundarynodes[2 * nx + 1 + il, 0] = NodeNumbering[il, 2 * nx]
    for ik in range(2 * nx + 1): Boundarynodes[2 * (nx + ny + 1) + ((2 * nx + 1) - ik) - 1, 0] = NodeNumbering[2 * ny, ik]
    for io in range(2 * ny + 1): Boundarynodes[4 * nx + 2 * ny + 3 + ((2 * ny + 1) - io) - 1, 0] = NodeNumbering[io, 0]

    _CACHE.update({
        'nl': nl, 'nss': nss, 'nq': nq, 'ElemntDof': ElemntDof, 'TotalDof': TotalDof, 'Dof': Dof, 'nelm': nelm, 
        'TotalNoofNodes': TotalNoofNodes, 'node': node, 'nx': nx, 'ny': ny, 'a': a, 'b': b, 
        'tl': tl, 'xg': xg, 'yg': yg, 'zx': zx, 'zy': zy, 
        'NodeNumbering': NodeNumbering, 'UnitLoadMatrix': UnitLoadMatrix, 
        'Boundarynodes': Boundarynodes, 'nbon': nbon, 'boundary_ranges': boundary_ranges, 'alfa': alfa,
        'e1': e1, 'e2': e2, 'pr12': pr12, 'pr13': pr13, 'pr23': pr23, 'g12': g12, 'g13': g13, 'g23': g23,
        'Xt': Xt, 'Xc': Xc, 'Yt': Yt, 'Yc': Yc, 'R': R, 'S': S, 'T': T,
        'INITIALIZED': True
    })

# =============================================================================
# RIGIDITY MATRIX & STRESS FUNCTIONS 
# =============================================================================
def RIGIDITY(nl, tl, alfa, nss, e1, e2, pr12, pr13, pr23, g12, g13, g23):
    thick = np.sum(tl) / 2.0
    zl = np.zeros((nl, 1))
    Rigiditymatrix = np.zeros((nss, nss))

    for i in range(nl):
        zl[i, 0] = -thick + tl[i, 0] if i == 0 else zl[i - 1, 0] + tl[i, 0]
        rgd = np.zeros((nss, nss))
        sf = 5.0 / 6.0

        pr21 = pr12[i, 0] * e2[i, 0] / e1[i, 0]
        pr31 = pr13[i, 0] * e2[i, 0] / e1[i, 0]
        pr32 = pr23[i, 0]
        det = (1.0 - pr12[i, 0] * pr21 - pr13[i, 0] * pr31 - pr23[i, 0] * pr32 
               - pr12[i, 0] * pr23[i, 0] * pr31 - pr13[i, 0] * pr32 * pr21)

        c11 = e1[i, 0] * (1.0 - pr23[i, 0] * pr32) / det
        c22 = e2[i, 0] * (1.0 - pr13[i, 0] * pr31) / det
        c33 = e2[i, 0] * (1.0 - pr12[i, 0] * pr21) / det
        c12 = e2[i, 0] * (pr12[i, 0] + pr13[i, 0] * pr32) / det
        c13 = e2[i, 0] * (pr13[i, 0] + pr12[i, 0] * pr23[i, 0]) / det
        c23 = e2[i, 0] * (pr23[i, 0] + pr13[i, 0] * pr21) / det

        p11 = c11 - c13**2 / c33
        p22 = c22 - c23**2 / c33
        p12 = c12 - c13 * c23 / c33
        p33 = g12[i, 0]
        p44 = g13[i, 0] if nl > 1 else g12[i, 0]
        p55 = g23[i, 0]

        c = np.cos(np.deg2rad(alfa[i, 0]))
        s = np.sin(np.deg2rad(alfa[i, 0]))
        c2, s2, cs = c**2, s**2, c * s
        cs2, cs3, c3s, cs4, c4, s4 = cs**2, cs * s2, cs * c2, c2**2 + s2**2, c2**2, s2**2

        q11 = c4 * p11 + cs2 * (2.0 * p12 + 4.0 * p33) + s4 * p22
        q22 = s4 * p11 + cs2 * (2.0 * p12 + 4.0 * p33) + c4 * p22
        q33 = cs2 * (p11 + p22 - 2.0 * (p33 + p12)) + cs4 * p33
        q12 = cs2 * (p11 + p22 - 4.0 * p33) + cs4 * p12
        q13 = c3s * (p11 - p12 - 2.0 * p33) + cs3 * (p12 - p22 + 2.0 * p33)
        q23 = c3s * (p12 - p22 + 2.0 * p33) + cs3 * (p11 - p12 - 2.0 * p33)
        q44 = c2 * p44 + s2 * p55
        q45 = cs * (p55 - p44)
        q55 = s2 * p44 + c2 * p55

        if i == 0:
            z, z2, z3 = zl[i, 0] + thick, (zl[i, 0]**2 - thick**2) / 2.0, (zl[i, 0]**3 + thick**3) / 3.0
        else:
            z, z2, z3 = zl[i, 0] - zl[i - 1, 0], (zl[i, 0]**2 - zl[i - 1, 0]**2) / 2.0, (zl[i, 0]**3 - zl[i - 1, 0]**3) / 3.0

        rgd[0, :6] = [q11 * z, q12 * z, q13 * z, -q11 * z2, -q12 * z2, -q13 * z2]
        rgd[1, :6] = [q12 * z, q22 * z, q23 * z, 0, -q22 * z2, -q23 * z2]
        rgd[2, :6] = [q13 * z, q23 * z, q33 * z, 0, 0, -q33 * z2]
        rgd[3, [0,3,4,5]] = [-q11 * z2, q11 * z3, q12 * z3, q13 * z3]
        rgd[4, [0,1,3,4,5]] = [-q12 * z2, -q22 * z2, q12 * z3, q22 * z3, q23 * z3]
        rgd[5, :6] = [-q13 * z2, -q23 * z2, -q33 * z2, q13 * z3, q23 * z3, q33 * z3]
        rgd[6, 6:8] = [q44 * z * sf, q45 * z * sf]
        rgd[7, 6:8] = [q45 * z * sf, q55 * z * sf]

        Rigiditymatrix += rgd
    return Rigiditymatrix

def STRESS_FSTD(DISPLACEMENTMATRIX, e1, e2, pr12, pr13, pr23, g12, g13, g23):
    nss1 = 6
    TotalNoofNodes, nelm, node, Dof, nq, nss = _CACHE['TotalNoofNodes'], _CACHE['nelm'], _CACHE['node'], _CACHE['Dof'], _CACHE['nq'], _CACHE['nss']
    NodeNumbering = _CACHE['NodeNumbering']
    ElemntDof, xg, yg, zx, zy = _CACHE['ElemntDof'], _CACHE['xg'], _CACHE['yg'], _CACHE['zx'], _CACHE['zy']
    tl, nl, alfa = _CACHE['tl'], _CACHE['nl'], _CACHE['alfa']
    
    row_indices, col_indices = np.where(NodeNumbering == 0)
    GlobalStrainMatrix = np.zeros((TotalNoofNodes, nss1))

    # PRECOMPUTATION: B-matrices and Gauss points are constant for the entire mesh
    B_matrices = []
    for iib in range(1, nq + 1):
        for jjb in range(1, nq + 1):
            zi_gauss, eta_gauss, _, _ = TWOPTGAUSSINTEGRATION(iib, jjb, nq)
            bb, _, _, _, _, _, _, _, _, _, _ = BMATRIX(nss, ElemntDof, Dof, xg, yg, 1, zi_gauss, eta_gauss, zx, zy, node)
            B_matrices.append(bb[0:6, :])

    # PRECOMPUTATION: Shape interpolation matrix
    ShapeMatrix = np.zeros((4, 4))
    for mmm, (eta_val, zi_val) in enumerate([(-np.sqrt(3), np.sqrt(3)), (np.sqrt(3), np.sqrt(3)), (np.sqrt(3), -np.sqrt(3)), (-np.sqrt(3), -np.sqrt(3))]):
        ShapeMatrix[mmm, :] = [(1 - eta_val) * (1 + zi_val) / 4.0, (1 + eta_val) * (1 + zi_val) / 4.0,
                               (1 + eta_val) * (1 - zi_val) / 4.0, (1 - eta_val) * (1 - zi_val) / 4.0]

    for mm in range(nelm):
        nxlocation, nylocation = row_indices[mm], col_indices[mm]
        gnode = [NodeNumbering[nxlocation - 1, nylocation - 1], NodeNumbering[nxlocation - 1, nylocation],
                 NodeNumbering[nxlocation - 1, nylocation + 1], NodeNumbering[nxlocation, nylocation + 1],
                 NodeNumbering[nxlocation + 1, nylocation + 1], NodeNumbering[nxlocation + 1, nylocation],
                 NodeNumbering[nxlocation + 1, nylocation - 1], NodeNumbering[nxlocation, nylocation - 1]]

        ElemDispMatrix = DISPLACEMENTMATRIX[(np.array(gnode, dtype=int) - 1).repeat(Dof) * Dof + np.tile(np.arange(Dof), len(gnode))]
        ElemDispMatrix = ElemDispMatrix.reshape(ElemntDof, 1)

        StrainGPMatrx = np.zeros((4, nss1))
        
        # Optimized B-Matrix utilization
        for b_idx, bb_mat in enumerate(B_matrices):
            StrainVector = bb_mat @ ElemDispMatrix
            if b_idx == 0: StrainGPMatrx[0, :] = StrainVector[:, 0]
            elif b_idx == 1: StrainGPMatrx[1, :] = StrainVector[:, 0]
            elif b_idx == 2: StrainGPMatrx[3, :] = StrainVector[:, 0]
            elif b_idx == 3: StrainGPMatrx[2, :] = StrainVector[:, 0]

        Strain4PtMatrx = ShapeMatrix @ StrainGPMatrx
        StrainMatrx = np.zeros((node, nss1))
        StrainMatrx[0, :], StrainMatrx[2, :], StrainMatrx[4, :], StrainMatrx[6, :] = Strain4PtMatrx[0, :], Strain4PtMatrx[1, :], Strain4PtMatrx[2, :], Strain4PtMatrx[3, :]
        StrainMatrx[1, :] = (StrainMatrx[0, :] + StrainMatrx[2, :]) / 2.0
        StrainMatrx[3, :] = (StrainMatrx[2, :] + StrainMatrx[4, :]) / 2.0
        StrainMatrx[5, :] = (StrainMatrx[4, :] + StrainMatrx[6, :]) / 2.0
        StrainMatrx[7, :] = (StrainMatrx[6, :] + StrainMatrx[0, :]) / 2.0

        for mn in range(node):
            GlobalStrainMatrix[int(gnode[mn]) - 1, :] += StrainMatrx[mn, :]

    nx, ny = _CACHE['nx'], _CACHE['ny']
    NodeNoRepeatMatrix = np.zeros((TotalNoofNodes, 2))
    NodeNoRepeatMatrix[:, 0] = np.arange(1, TotalNoofNodes + 1)
    NewNodeNumbering = np.ones((2 * ny + 3, 2 * nx + 3))
    NewNodeNumbering[1:2 * ny + 2, 1:2 * nx + 2] = NodeNumbering

    for xx in range(1, 2 * ny + 2):
        for yy in range(1, 2 * nx + 2):
            NodeNumber = int(NodeNumbering[xx - 1, yy - 1])
            if NodeNumber != 0:
                count = sum(1 for ss in range(-1, 2) for rr in range(-1, 2) if NewNodeNumbering[xx + ss, yy + rr] == 0)
                NodeNoRepeatMatrix[NodeNumber - 1, 1] = count

    for ikk in range(TotalNoofNodes):
        if NodeNoRepeatMatrix[ikk, 1] > 0:
            GlobalStrainMatrix[ikk, :] /= NodeNoRepeatMatrix[ikk, 1]

    for i in range(0, 2 * ny + 1, 2):
        for j in range(0, 2 * nx - 1, 2):
            Node2X = int(NodeNumbering[i, j]) - 1
            GlobalStrainMatrix[Node2X + 1, :] = (GlobalStrainMatrix[Node2X, :] + GlobalStrainMatrix[Node2X + 2, :]) / 2.0

    for i in range(0, 2 * ny - 1, 2):
        Adjstmnt = 0.0
        for j in range(0, 2 * nx + 1, 2):
            Node2X = int(NodeNumbering[i, j]) - 1
            MidNode2Y = int(NodeNumbering[i, j] + 2 * nx + 1 - Adjstmnt) - 1
            Node2Y = int(NodeNumbering[i, j] + 2 * nx + 2 + nx) - 1
            Adjstmnt += 1
            GlobalStrainMatrix[MidNode2Y, :] = (GlobalStrainMatrix[Node2X, :] + GlobalStrainMatrix[Node2Y, :]) / 2.0

    thickness, Noofdivisioneachlayer = np.sum(tl), 5
    NoofDivisions = int(Noofdivisioneachlayer * nl)
    GlobalLayerwiseStress = np.zeros((TotalNoofNodes, 3 * (NoofDivisions + 1)))

    thickinterval = tl / Noofdivisioneachlayer
    Zinterval = np.zeros((NoofDivisions + 1, 1))
    ZvalMat = np.zeros((int(nl) + 1, 1))
    ZvalMat[0, 0] = -thickness / 2.0
    for i in range(1, int(nl) + 1): ZvalMat[i, 0] = ZvalMat[i - 1, 0] + tl[i - 1, 0]
    
    countthickness = 0
    for i in range(NoofDivisions + 1):
        if i == 0:
            Zinterval[i, 0] = -thickness / 2.0
        else:
            layer = int(np.ceil(countthickness / Noofdivisioneachlayer)) - 1
            Zinterval[i, 0] = Zinterval[i - 1, 0] + thickinterval[layer, 0]
        countthickness += 1

    GlobalLayerwiseStrain = np.zeros((TotalNoofNodes, 3 * (NoofDivisions + 1)))
    for ii in range(NoofDivisions + 1):
        GlobalLayerwiseStrain[:, ii * 3] = GlobalStrainMatrix[:, 0] + Zinterval[ii, 0] * GlobalStrainMatrix[:, 3]
        GlobalLayerwiseStrain[:, ii * 3 + 1] = GlobalStrainMatrix[:, 1] + Zinterval[ii, 0] * GlobalStrainMatrix[:, 4]
        GlobalLayerwiseStrain[:, ii * 3 + 2] = GlobalStrainMatrix[:, 2] + Zinterval[ii, 0] * GlobalStrainMatrix[:, 5]

    count = 0
    for ii in range(NoofDivisions + 1):
        if Zinterval[ii, 0] > ZvalMat[count + 1, 0] and abs(ZvalMat[count + 1, 0] - Zinterval[ii, 0]) > 1e-10:
            count += 1
        i_layer = count

        pr21_val = pr12[i_layer, 0] * e2[i_layer, 0] / e1[i_layer, 0]
        pr31_val = pr13[i_layer, 0] * e2[i_layer, 0] / e1[i_layer, 0]
        pr32_val = pr23[i_layer, 0]
        
        det = (1.0 - pr12[i_layer, 0] * pr21_val - pr13[i_layer, 0] * pr31_val - pr23[i_layer, 0] * pr32_val 
               - pr12[i_layer, 0] * pr23[i_layer, 0] * pr31_val - pr13[i_layer, 0] * pr32_val * pr21_val)
        
        c11 = e1[i_layer, 0] * (1.0 - pr23[i_layer, 0] * pr32_val) / det
        c22 = e2[i_layer, 0] * (1.0 - pr13[i_layer, 0] * pr31_val) / det
        c33 = e2[i_layer, 0] * (1.0 - pr12[i_layer, 0] * pr21_val) / det
        c12 = e2[i_layer, 0] * (pr12[i_layer, 0] + pr13[i_layer, 0] * pr32_val) / det
        c13 = e2[i_layer, 0] * (pr13[i_layer, 0] + pr12[i_layer, 0] * pr23[i_layer, 0]) / det
        c23 = e2[i_layer, 0] * (pr23[i_layer, 0] + pr13[i_layer, 0] * pr21_val) / det

        p11, p22, p12, p33 = c11 - c13**2 / c33, c22 - c23**2 / c33, c12 - c13 * c23 / c33, g12[i_layer, 0]
        
        c, s = np.cos(np.radians(alfa[i_layer, 0])), np.sin(np.radians(alfa[i_layer, 0]))
        c2, s2, cs = c**2, s**2, c * s
        cs2, cs3, c3s, cs4, c4, s4 = cs**2, cs * s2, cs * c2, c2**2 + s2**2, c2**2, s2**2

        q11 = c4 * p11 + cs2 * (2.0 * p12 + 4.0 * p33) + s4 * p22
        q22 = s4 * p11 + cs2 * (2.0 * p12 + 4.0 * p33) + c4 * p22
        q33 = cs2 * (p11 + p22 - 2.0 * (p33 + p12)) + cs4 * p33
        q12 = cs2 * (p11 + p22 - 4.0 * p33) + cs4 * p12
        q13 = c3s * (p11 - p12 - 2.0 * p33) + cs3 * (p12 - p22 + 2.0 * p33)
        q23 = c3s * (p12 - p22 + 2.0 * p33) + cs3 * (p11 - p12 - 2.0 * p33)

        TransMat = np.array([[c2, s2, 2 * cs], [s2, c2, -2 * cs], [-cs, cs, c2 - s2]])
        QMatrix = np.array([[q11, q12, q13], [q12, q22, q23], [q13, q23, q33]])

        RowLayerwiseStrain = GlobalLayerwiseStrain[:, ii * 3:ii * 3 + 3].T 
        RowLayerwiseStress = TransMat @ (QMatrix @ RowLayerwiseStrain)
        GlobalLayerwiseStress[:, ii * 3:ii * 3 + 3] = RowLayerwiseStress.T

    TotalLayerwiseStressX = GlobalLayerwiseStress[:, 0::3]
    TotalLayerwiseStressY = GlobalLayerwiseStress[:, 1::3]
    TotalLayerwiseStressXY = GlobalLayerwiseStress[:, 2::3]

    return TotalLayerwiseStressX, TotalLayerwiseStressY, TotalLayerwiseStressXY

# =============================================================================
# EVALUATION OF FAILURE LOAD
# =============================================================================
def evaluate_failure_load(e1_in, e2_in, pr12_in, pr13_in, pr23_in, g12_in, g13_in, g23_in, Xt_in, Xc_in, Yt_in, Yc_in, R_in, S_in, T_in, show_prints=False):
    initialize_cache()
    
    nl = _CACHE['nl']
    alfa = _CACHE['alfa']
    e1, e2 = np.full((nl, 1), e1_in), np.full((nl, 1), e2_in)
    pr12, pr13, pr23 = np.full((nl, 1), pr12_in), np.full((nl, 1), pr13_in), np.full((nl, 1), pr23_in)
    g12, g13, g23 = np.full((nl, 1), g12_in), np.full((nl, 1), g13_in), np.full((nl, 1), g23_in)
    Xt, Xc = np.full((nl, 1), Xt_in), np.full((nl, 1), Xc_in)
    Yt, Yc = np.full((nl, 1), Yt_in), np.full((nl, 1), Yc_in)
    R, S, T = np.full((nl, 1), R_in), np.full((nl, 1), S_in), np.full((nl, 1), T_in)

    # PRECOMPUTATION: Matrix Assembly per Layer Set
    Rigiditymatrix = RIGIDITY(nl, _CACHE['tl'], alfa, _CACHE['nss'], e1, e2, pr12, pr13, pr23, g12, g13, g23)
    
    # PRECOMPUTATION: Element Stiffness Matrix (Uniform Mesh)
    stiffnessmatrix = np.zeros((_CACHE['ElemntDof'], _CACHE['ElemntDof']))
    for i in range(1, _CACHE['nq'] + 1):
        for j in range(1, _CACHE['nq'] + 1):
            zi, eta, hi, hj = TWOPTGAUSSINTEGRATION(i, j, _CACHE['nq'])
            bb, zac, _, _, _, _, _, _, _, _, _ = BMATRIX(_CACHE['nss'], _CACHE['ElemntDof'], _CACHE['Dof'], _CACHE['xg'], _CACHE['yg'], 1, zi, eta, _CACHE['zx'], _CACHE['zy'], _CACHE['node'])
            stiffnessmatrix += (bb.T @ Rigiditymatrix @ bb) * zac * hi * hj

    # GLOBAL ASSEMBLY: Sparse Matrix Construction 
    nelm = _CACHE['nelm']
    ElemntDof = _CACHE['ElemntDof']
    TotalDof = _CACHE['TotalDof']
    Dof = _CACHE['Dof']
    
    total_entries = nelm * ElemntDof * ElemntDof
    I = np.zeros(total_entries, dtype=np.int32)
    J = np.zeros(total_entries, dtype=np.int32)
    V = np.zeros(total_entries, dtype=np.float64)

    flat_indices = np.where(_CACHE['NodeNumbering'].flatten('F') == 0)[0]
    row_indices, col_indices = np.unravel_index(flat_indices, _CACHE['NodeNumbering'].shape, order='F')
    
    idx = 0
    Ke_flat = stiffnessmatrix.ravel()

    for m_idx in range(nelm):
        nxloc, nyloc = row_indices[m_idx], col_indices[m_idx]
        
        gnode = np.array([
            _CACHE['NodeNumbering'][nxloc - 1, nyloc - 1],
            _CACHE['NodeNumbering'][nxloc - 1, nyloc],
            _CACHE['NodeNumbering'][nxloc - 1, nyloc + 1],
            _CACHE['NodeNumbering'][nxloc, nyloc + 1],
            _CACHE['NodeNumbering'][nxloc + 1, nyloc + 1],
            _CACHE['NodeNumbering'][nxloc + 1, nyloc],
            _CACHE['NodeNumbering'][nxloc + 1, nyloc - 1],
            _CACHE['NodeNumbering'][nxloc, nyloc - 1]
        ])
        
        # Local to Global Mapping (Vectorized layout)
        edofs = np.zeros(ElemntDof, dtype=np.int32)
        for mn in range(ElemntDof):
            xinode = int(np.ceil((mn + 1) / Dof))
            edofs[mn] = int(np.round((gnode[xinode - 1] - (xinode - (mn + 1) / Dof)) * Dof)) - 1
            
        edof_grid_I, edof_grid_J = np.meshgrid(edofs, edofs, indexing='ij')
        
        n_entries = ElemntDof ** 2
        I[idx:idx+n_entries] = edof_grid_I.ravel()
        J[idx:idx+n_entries] = edof_grid_J.ravel()
        V[idx:idx+n_entries] = Ke_flat
        
        idx += n_entries

    # Convert mapping directly to LIL sparse matrix for efficient diagonal penalty scaling
    GlobalStiffnessMatrix = sp.coo_matrix((V, (I, J)), shape=(TotalDof, TotalDof)).tolil()

    # BOUNDARY CONDITIONS:
    for side in range(4):
        b_cond = _CACHE['nbon'][side]
        if b_cond == 0: continue
        start_m, end_m = _CACHE['boundary_ranges'][side + 1]
        nodes = _CACHE['Boundarynodes'][start_m:end_m, 0]
        
        if b_cond == 1:
            nodaldisp = np.array([1, 1, 1, 1, 1])
        elif side in [0, 2]:
            nodaldisp = np.array([1, 0, 1, 1, 0])
        else:
            nodaldisp = np.array([0, 1, 1, 0, 1])
            
        for m in nodes:
            nodeDofno = int(m - 1) * Dof + np.arange(Dof)
            for dof_idx in range(Dof):
                if nodaldisp[dof_idx] == 1:
                    GlobalStiffnessMatrix[nodeDofno[dof_idx], nodeDofno[dof_idx]] += 10e10

    # SOLVER:
    GlobalStiffnessMatrix = GlobalStiffnessMatrix.tocsr()
    
    UnitDispMatrix = spsolve(GlobalStiffnessMatrix, _CACHE['UnitLoadMatrix']).reshape(-1, 1)
    
    UnitStressX, UnitStressY, UnitStressXY = STRESS_FSTD(UnitDispMatrix, e1, e2, pr12, pr13, pr23, g12, g13, g23)
    def check_failure_index(loadvalue):
        SigmaX = UnitStressX * loadvalue
        SigmaY = UnitStressY * loadvalue
        SigmaXY = UnitStressXY * loadvalue
        
        MaxFITsaiWu = 0.0
        Noofdivisioneachlayer = 5
        div_count = Noofdivisioneachlayer + 1
    
        boundary_idx = _CACHE['Boundarynodes'][:, 0] - 1
        

        for lay_idx in range(nl):
            xt, xc = Xt[lay_idx, 0], Xc[lay_idx, 0]
            yt, yc = Yt[lay_idx, 0], Yc[lay_idx, 0]
            r = R[lay_idx, 0]
            
            F1 = (1.0 / xt) - (1.0 / xc)
            F2 = (1.0 / yt) - (1.0 / yc)
            F11 = 1.0 / (xt * xc)
            F22 = 1.0 / (yt * yc)
            F12 = -1.0 / (2.0 * np.sqrt(xt * xc * yt * yc))
            F66 = 1.0 / (r**2)

            for div_idx in range(div_count):
                colA = (lay_idx * Noofdivisioneachlayer) + div_idx
                SX, SY, SXY = SigmaX[:, colA], SigmaY[:, colA], SigmaXY[:, colA]
                
                # Calculate FI for all nodes
                FI = (F1 * SX) + (F2 * SY) + (F11 * SX**2) + (F22 * SY**2) + (F12 * SX * SY * 2) + (F66 * SXY**2)

                FI[boundary_idx] = 0.0
            
                Max_Node_FI = np.max(FI)
                if Max_Node_FI > MaxFITsaiWu:
                    MaxFITsaiWu = Max_Node_FI
                                     
        return MaxFITsaiWu

    loadvalue = 1800.0

    MaxFITsaiWu = check_failure_index(loadvalue)
    
    if not np.isclose(MaxFITsaiWu, 1.0, atol=1e-5):
        MaxFI1 = MaxFITsaiWu
        load1 = loadvalue
        loadvalue = loadvalue / MaxFI1
        load2 = loadvalue
        
        MaxFITsaiWu= check_failure_index(loadvalue)
        MaxFI2 = MaxFITsaiWu
        
        Constant = (MaxFI2 - MaxFI1) / (load2 - load1 + 1e-12)
        loadvalue = (1.0 - MaxFI1 + Constant * load1) / (Constant + 1e-12)
        
        MaxFITsaiWu = check_failure_index(loadvalue)
        Error = abs(MaxFITsaiWu - 1.0)
        
        while Error > 1e-5:
            if (MaxFI2 - 1.0) > (MaxFI1 - 1.0):
                MaxFI2 = MaxFITsaiWu
                load2 = loadvalue
            else:
                MaxFI1 = MaxFITsaiWu
                load1 = loadvalue
                
            Constant = (MaxFI2 - MaxFI1) / (load2 - load1 + 1e-12)
            loadvalue = (1.0 - MaxFI1 + Constant * load1) / (Constant + 1e-12)
            
            MaxFITsaiWu = check_failure_index(loadvalue)
            Error = abs(MaxFITsaiWu - 1.0)
            
            
    return loadvalue, MaxFITsaiWu