export function paletteHelp(palette:string){
 return palette==='diverging'?'低端蓝色、中间浅色、高端红色。Auto使用对称范围时，负值蓝、0浅色、正值红；手动非对称范围时，浅色对应变换后色标的中点。':'从浅到深表示当前色标中的低值到高值，适合观察P等非负张量；是否有负数仍需看colorbar刻度。';
}
export function reducerHelp(reducer:string){
 return reducer==='maxabs'?'每个缩小区域取绝对值最大的原始数，并保留正负号。例如[−10,1,2,3]显示−10；适合找离群值和尖峰。':'每个缩小区域取有限数值的均值。例如[−10,1,2,3]显示−1；适合看整体趋势，但正负可能抵消，尖峰会被平滑。';
}
