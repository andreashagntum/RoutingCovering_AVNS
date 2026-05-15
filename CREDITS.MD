# Credits

Parts of this codebase are adapted from VeRyPy (https://github.com/yorak/VeRyPy), 
by Jussi Rasku, under the MIT License.
Original copyright (c) 2021 Jussi Rasku. All rights reserved.
In particular, the following code was adapted:
- Implementation of 1point, 2point, and 2optstar inter-route operators
- Implementation of 2opt, exchange, and relocate intra-route operators
- Decorators implemented in avns.local_search.decorators
- RouteData class used by the aforementioned operators
- 
Adjustments and extensions have been made to account for the peculiarities of the underlying problem, which include:
rejection of nonchanging moves, acceptance of non-improving moves, inclusion of covering cost, and inclusion of
additional capacity and route length restrictions.

# VeRyPy License
MIT License

Copyright (c) 2019 Jussi Rasku

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.