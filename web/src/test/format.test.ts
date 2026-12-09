import { describe, expect, it } from 'vitest'
import { dayDate, pct, pval, signedPct, titleCase, units } from '../format'

describe('format', () => {
  it('formats units compactly', () => {
    expect(units(12_661_572)).toBe('12.66M')
    expect(units(485_783)).toBe('486k')
    expect(units(18_628)).toBe('18.6k')
    expect(units(997)).toBe('997')
  })
  it('formats percentages', () => {
    expect(pct(0.1284)).toBe('12.8%')
    expect(signedPct(0.148, 1)).toBe('+14.8%')
    expect(pval(0.0001)).toBe('<0.001')
  })
  it('title-cases Favorita family names', () => {
    expect(titleCase('HOME AND KITCHEN II')).toBe('Home and Kitchen II')
    expect(titleCase('LIQUOR,WINE,BEER')).toBe('Liquor, Wine, Beer')
    expect(titleCase('BREAD/BAKERY')).toBe('Bread/Bakery')
  })
  it('reads ISO dates as calendar days, not shifted by time zone', () => {
    expect(dayDate('2017-08-19')).toBe('Sat 19 Aug')
  })
})
