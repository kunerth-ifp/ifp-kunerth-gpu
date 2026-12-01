IFP_Algo_011226_(a_,b_)=
{

my(N=a_ * b_);
my(sd=#digits(N));

print(" N =: ", N, " no. of digits =: ", sd);	

for(multiplier=1, 1350,

	MN = multiplier * N;	

for(n_=1, 45,

for(m_=1, n_-1,								

	mult = n_ * m_;	

	mN = mult * MN; 
	
	 a = n_^2 - m_^2;

if(kronecker(mN,a)==1,

/*	n = lift(sqrt(Mod(mN,a)));	*/

	mn = mN % a;	

for(z=1, a\2,

if(issquare(n2=mn+a*z)==1,

for(s=0, 1, 

	n = a*s + (1-2*s)*round(sqrt(n2));	

M = (mN - n^2) \ a;
			
q = lift(Mod(M/n,a));

r = (M - n*q) \ a;	

b = a*q + 2*n;

c = 4*r - q^2;

xi = (- b + 2*sqrt(mN)) \ a^2;

forprime(q=3, 1499,

if(kronecker(mN, q)==1  &&  a%q<>0,

	x0 = lift(Mod((-b + 2*MSR_(mN,q,2)) / a^2, q^2)) + (xi\q^2) * q^2; 

for(j=0, 1350,

	x = x0 + j*q^2;

if(issquare(y2=a^2*x^2+2*b*x-c)==1, 

y = round(sqrt(y2));

u = a^2*x + b;

g_c_d=gcd(a*y-u,N);

if(g_c_d + N/g_c_d <> N+1,

print(" multiplier =: ", multiplier, " n_ =: ", n_, " m_ =: ", m_, " mult =: ", mult, " a =: ", a, " b =: ", b, " c =: ", c, " q =: ", q, " xi =: ", xi, " j =: ", j, " factor =: ", g_c_d); 

break(7), 

""), 

"");

),

"");

);

),

"");

),

"");

);

);

);

}






MSR_(m,p,k)=   
{
	/*  NB:  MSR_(m,p,k) function calculates Modular Square Root (power of a prime)	*/  
	
	my(s);

	my(A);
	my(B);

	my(sk);
	
	s = lift(sqrt(Mod(m,p)));

if(k==1, return(s),

	A = lift(Mod(m,p^k)^((p^k-2*(p^(k-1))+1)/2));

	B = lift(Mod(s,p^k)^(p^(k-1)));	

	sk =  lift(Mod(B*A, p^k));

	return(sk);

);	













