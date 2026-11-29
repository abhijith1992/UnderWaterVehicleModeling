"""Educational 2-D incompressible finite-volume MAC solver on stretched grids.
Dependencies: numpy, scipy, matplotlib. Units: SI. Density is constant.
Run: python solver.py
"""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized


def faces(n, stretch=0.0):
    """Uniform for stretch=0; symmetric tanh clustering near both walls otherwise."""
    s = np.linspace(0., 1., n + 1)
    return s if stretch == 0 else (np.tanh(stretch * (2*s - 1))/np.tanh(stretch) + 1)/2


class MAC:
    def __init__(self, nx=24, ny=24, re=100., stretch=1.5, lid=1.):
        self.nx, self.ny = nx, ny
        self.xf, self.yf = faces(nx, stretch), faces(ny, stretch)
        self.xc = (self.xf[:-1]+self.xf[1:])/2
        self.yc = (self.yf[:-1]+self.yf[1:])/2
        self.dx, self.dy = np.diff(self.xf), np.diff(self.yf)
        self.rho, self.nu, self.lid = 1., 1./re, lid
        # u[j,i] is on vertical faces; v[j,i] on horizontal faces.
        self.u = np.zeros((ny, nx+1)); self.v = np.zeros((ny+1,nx))
        self.p = np.zeros((ny,nx))
        self._solve_p = self._build_poisson()

    def _build_poisson(self):
        """Matrix for -div(grad p), homogeneous Neumann walls; fix one gauge."""
        nx, ny = self.nx, self.ny
        a = lil_matrix((nx*ny, nx*ny))
        for j in range(ny):
            for i in range(nx):
                k = j*nx+i
                for ii,jj,c in [
                    (i-1,j, self.dy[j]/(self.xc[i]-self.xc[i-1]) if i>0 else 0),
                    (i+1,j, self.dy[j]/(self.xc[i+1]-self.xc[i]) if i<nx-1 else 0),
                    (i,j-1, self.dx[i]/(self.yc[j]-self.yc[j-1]) if j>0 else 0),
                    (i,j+1, self.dx[i]/(self.yc[j+1]-self.yc[j]) if j<ny-1 else 0)]:
                    if c:
                        a[k,k] += c; a[k,jj*nx+ii] -= c
        # Fix pressure gauge. Replace one equation; the removed equation is
        # redundant because all face fluxes sum to zero.
        a[0,:] = 0; a[0,0] = 1
        return factorized(a.tocsc())

    def divergence(self, u=None, v=None):
        u = self.u if u is None else u
        v = self.v if v is None else v
        return ((u[:,1:]-u[:,:-1])/self.dx[None,:]
                +(v[1:,:]-v[:-1,:])/self.dy[:,None])

    def _u_rhs(self,u,v):
        """Finite-volume convection (donor cell) + diffusion on u dual volumes."""
        rhs=np.zeros_like(u)
        for j in range(self.ny):
            for i in range(1,self.nx):
                dw=self.xf[i]-self.xc[i-1]; de=self.xc[i]-self.xf[i]
                width=dw+de; height=self.dy[j]
                # u-control-volume west/east faces lie at adjacent p-cell centers
                uw=(u[j,i-1]*de+u[j,i]*dw)/width
                ue=(u[j,i]*de+u[j,i+1]*dw)/width
                fw=uw*height; fe=ue*height
                # north/south flux: interpolate v from neighboring horizontal faces
                vs=0.5*(v[j,i-1]+v[j,i]); vn=0.5*(v[j+1,i-1]+v[j+1,i])
                fs=vs*width; fn=vn*width
                us= u[j,i] if fs>=0 else (u[j-1,i] if j>0 else -u[j,i])
                un= u[j,i] if fn>=0 else (u[j+1,i] if j<self.ny-1 else 2*self.lid-u[j,i])
                adv=(fe*(u[j,i] if fe>=0 else u[j,i+1])
                     -fw*(u[j,i-1] if fw>=0 else u[j,i]) + fn*un-fs*us)
                diff=self.nu*((u[j,i+1]-u[j,i])/ (self.xf[i+1]-self.xf[i])*height
                         -(u[j,i]-u[j,i-1])/(self.xf[i]-self.xf[i-1])*height)
                if j>0: diff+=self.nu*(u[j-1,i]-u[j,i])*width/(self.yc[j]-self.yc[j-1])
                else: diff+=self.nu*(-u[j,i]-u[j,i])*width/self.dy[j]
                if j<self.ny-1: diff+=self.nu*(u[j+1,i]-u[j,i])*width/(self.yc[j+1]-self.yc[j])
                else: diff+=self.nu*(2*self.lid-u[j,i]-u[j,i])*width/self.dy[j]
                rhs[j,i]=(-adv+diff)/(width*height)
        return rhs

    def _v_rhs(self,u,v):
        rhs=np.zeros_like(v)
        for j in range(1,self.ny):
            for i in range(self.nx):
                ds=self.yf[j]-self.yc[j-1]; dn=self.yc[j]-self.yf[j]
                height=ds+dn; width=self.dx[i]
                vs=(v[j-1,i]*dn+v[j,i]*ds)/height
                vn=(v[j,i]*dn+v[j+1,i]*ds)/height
                fs=vs*width; fn=vn*width
                uw=0.5*(u[j-1,i]+u[j,i]); ue=0.5*(u[j-1,i+1]+u[j,i+1])
                fw=uw*height; fe=ue*height
                vw=v[j,i] if fw>=0 else (v[j,i-1] if i>0 else -v[j,i])
                ve=v[j,i] if fe>=0 else (v[j,i+1] if i<self.nx-1 else -v[j,i])
                adv=(fn*(v[j,i] if fn>=0 else v[j+1,i])
                     -fs*(v[j-1,i] if fs>=0 else v[j,i])+fe*ve-fw*vw)
                diff=self.nu*((v[j+1,i]-v[j,i])/(self.yf[j+1]-self.yf[j])*width
                         -(v[j,i]-v[j-1,i])/(self.yf[j]-self.yf[j-1])*width)
                if i>0: diff+=self.nu*(v[j,i-1]-v[j,i])*height/(self.xc[i]-self.xc[i-1])
                else: diff+=self.nu*(-2*v[j,i])*height/self.dx[i]
                if i<self.nx-1: diff+=self.nu*(v[j,i+1]-v[j,i])*height/(self.xc[i+1]-self.xc[i])
                else: diff+=self.nu*(-2*v[j,i])*height/self.dx[i]
                rhs[j,i]=(-adv+diff)/(width*height)
        return rhs

    def step(self,dt):
        us=self.u+dt*self._u_rhs(self.u,self.v)
        vs=self.v+dt*self._v_rhs(self.u,self.v)
        # Boundary normal velocities remain zero (impermeable walls).
        us[:,0]=us[:,-1]=0.; vs[0,:]=vs[-1,:]=0.
        # A p equation per cell: sum face (grad p)*area = div(u*)*volume/dt
        b=-(self.divergence(us,vs)*self.dy[:,None]*self.dx[None,:]/dt).ravel()
        b[0]=0.
        p=self._solve_p(b).reshape(self.ny,self.nx)
        self.u=us; self.v=vs
        self.u[:,1:-1]-=dt*(p[:,1:]-p[:,:-1])/(self.xc[1:]-self.xc[:-1])[None,:]
        self.v[1:-1,:]-=dt*(p[1:,:]-p[:-1,:])/(self.yc[1:]-self.yc[:-1])[:,None]
        self.p=p
        return float(np.max(np.abs(self.divergence())))

    def stable_dt(self,cfl=0.25):
        h=min(self.dx.min(),self.dy.min())
        vmax=max(1.,np.max(np.abs(self.u)),np.max(np.abs(self.v)))
        return min(cfl*h/vmax, 0.12*h*h/self.nu)

    def run(self,steps=1000,report=200):
        for k in range(1,steps+1):
            dt=self.stable_dt()
            err=self.step(dt)
            if k%report==0: print(f'step={k:5d}, dt={dt:.3e}, max|div|={err:.3e}')
        return self

    def cell_velocity(self):
        return (0.5*(self.u[:,:-1]+self.u[:,1:]),
                0.5*(self.v[:-1,:]+self.v[1:,:]))

if __name__=='__main__':
    import matplotlib.pyplot as plt
    s=MAC(nx=24,ny=24,re=100.,stretch=1.5).run(steps=1000)
    uc,vc=s.cell_velocity()
    fig,ax=plt.subplots(figsize=(6,5))
    ax.contourf(s.xc,s.yc,np.hypot(uc,vc),levels=20)
    ax.quiver(s.xc[::2],s.yc[::2],uc[::2,::2],vc[::2,::2],color='k')
    ax.set(xlabel='x/L',ylabel='y/L',title='Lid-driven cavity, Re=100')
    fig.tight_layout(); fig.savefig('cavity.png',dpi=160)
    print('Final divergence:',np.max(np.abs(s.divergence())))
