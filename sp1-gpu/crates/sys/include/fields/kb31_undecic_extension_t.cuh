#pragma once

#include "fields/kb31_t.cuh"
// #include <cstdio>

#ifdef __CUDA_ARCH__
#define FUN __host__ __device__
#endif
#ifndef __CUDA_ARCH__
#define FUN inline
#endif

class bb31_cipolla_t {
  public:
    kb31_t real;
    kb31_t imag;

    FUN bb31_cipolla_t(kb31_t real, kb31_t imag) {
        this->real = kb31_t(real);
        this->imag = kb31_t(imag);
    }

    FUN static bb31_cipolla_t one() { return bb31_cipolla_t(kb31_t::one(), kb31_t::zero()); }

    FUN bb31_cipolla_t mul_ext(bb31_cipolla_t other, kb31_t nonresidue) {
        kb31_t new_real = real * other.real + nonresidue * imag * other.imag;
        kb31_t new_imag = real * other.imag + imag * other.real;
        return bb31_cipolla_t(new_real, new_imag);
    }

    FUN bb31_cipolla_t pow(uint32_t exponent, kb31_t nonresidue) {
        bb31_cipolla_t result = bb31_cipolla_t::one();
        bb31_cipolla_t base = *this;

        while (exponent) {
            if (exponent & 1) {
                result = result.mul_ext(base, nonresidue);
            }
            exponent >>= 1;
            base = base.mul_ext(base, nonresidue);
        }

        return result;
    }
};

namespace constants {
#ifdef __CUDA_ARCH__
__constant__ constexpr const kb31_t frobenius_const[121] = {
    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(2025417383)),
    kb31_t(int(893097478)),  kb31_t(int(1055628524)), kb31_t(int(371097743)),
    kb31_t(int(783080652)),  kb31_t(int(551873919)),  kb31_t(int(975447372)),
    kb31_t(int(1911661058)), kb31_t(int(1120315597)), kb31_t(int(725228131)),
    kb31_t(int(23163591)),   kb31_t(int(1581543646)), kb31_t(int(158092737)),
    kb31_t(int(1489596180)), kb31_t(int(1551471068)), kb31_t(int(926804122)),
    kb31_t(int(63707281)),   kb31_t(int(23346543)),   kb31_t(int(1116413767)),
    kb31_t(int(591320917)),  kb31_t(int(2072388627)), kb31_t(int(1015712515)),
    kb31_t(int(1194804571)), kb31_t(int(1884532305)), kb31_t(int(1292303215)),
    kb31_t(int(1269684825)), kb31_t(int(485809967)),  kb31_t(int(833633853)),
    kb31_t(int(1448191035)), kb31_t(int(846994740)),  kb31_t(int(264429532)),
    kb31_t(int(1662837346)), kb31_t(int(35441895)),   kb31_t(int(994447934)),
    kb31_t(int(165371227)),  kb31_t(int(580730238)),  kb31_t(int(17145763)),
    kb31_t(int(240115926)),  kb31_t(int(349032602)),  kb31_t(int(385905187)),
    kb31_t(int(853195904)),  kb31_t(int(1460929421)), kb31_t(int(1361533526)),
    kb31_t(int(974417057)),  kb31_t(int(2056095028)), kb31_t(int(123127816)),
    kb31_t(int(425767134)),  kb31_t(int(1252524114)), kb31_t(int(1835872568)),
    kb31_t(int(220048765)),  kb31_t(int(344782800)),  kb31_t(int(1024718680)),
    kb31_t(int(15294755)),   kb31_t(int(1415857220)), kb31_t(int(655626439)),
    kb31_t(int(1850160005)), kb31_t(int(1744716748)), kb31_t(int(545496542)),
    kb31_t(int(1311482111)), kb31_t(int(12507445)),   kb31_t(int(1362334873)),
    kb31_t(int(33338483)),   kb31_t(int(1388623653)), kb31_t(int(738392811)),
    kb31_t(int(1542688575)), kb31_t(int(1084459302)), kb31_t(int(1029086899)),
    kb31_t(int(1337633126)), kb31_t(int(1073803597)), kb31_t(int(1187824848)),
    kb31_t(int(705027526)),  kb31_t(int(1457533425)), kb31_t(int(1039188683)),
    kb31_t(int(548260143)),  kb31_t(int(964943025)),  kb31_t(int(33651000)),
    kb31_t(int(1179867128)), kb31_t(int(2120592496)), kb31_t(int(87575077)),
    kb31_t(int(380995787)),  kb31_t(int(128216660)),  kb31_t(int(1730135007)),
    kb31_t(int(1805601091)), kb31_t(int(1018987890)), kb31_t(int(2055795483)),
    kb31_t(int(1026497087)), kb31_t(int(1542823442)), kb31_t(int(897121768)),
    kb31_t(int(1797271125)), kb31_t(int(912911343)),  kb31_t(int(262587762)),
    kb31_t(int(1446298999)), kb31_t(int(181334878)),  kb31_t(int(2087063105)),
    kb31_t(int(689086289)),  kb31_t(int(1912172147)), kb31_t(int(1547638578)),
    kb31_t(int(645142558)),  kb31_t(int(669953569)),  kb31_t(int(848785415)),
    kb31_t(int(694072094)),  kb31_t(int(1139523815)), kb31_t(int(1933098011)),
    kb31_t(int(1598720436)), kb31_t(int(515058844)),  kb31_t(int(496240222)),
    kb31_t(int(818022721)),  kb31_t(int(655305502)),  kb31_t(int(1334631360)),
    kb31_t(int(26337853)),
};

__constant__ constexpr const kb31_t double_frobenius_const[121] = {

    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(1685847051)),
    kb31_t(int(904261052)),  kb31_t(int(1066803015)), kb31_t(int(1261406095)),
    kb31_t(int(1249273408)), kb31_t(int(1447572554)), kb31_t(int(1611478278)),
    kb31_t(int(1401311083)), kb31_t(int(1385924318)), kb31_t(int(1799228379)),
    kb31_t(int(353553836)),  kb31_t(int(329189335)),  kb31_t(int(2051178854)),
    kb31_t(int(1390642111)), kb31_t(int(494827536)),  kb31_t(int(1204941833)),
    kb31_t(int(1786481666)), kb31_t(int(391804141)),  kb31_t(int(1067725549)),
    kb31_t(int(662907792)),  kb31_t(int(1502462486)), kb31_t(int(1845214136)),
    kb31_t(int(2122821423)), kb31_t(int(1177996308)), kb31_t(int(620064637)),
    kb31_t(int(625695425)),  kb31_t(int(1245042992)), kb31_t(int(1731524106)),
    kb31_t(int(402468304)),  kb31_t(int(216598991)),  kb31_t(int(395779808)),
    kb31_t(int(341569302)),  kb31_t(int(1280158562)), kb31_t(int(1105364316)),
    kb31_t(int(204461167)),  kb31_t(int(2074643605)), kb31_t(int(675373114)),
    kb31_t(int(927721260)),  kb31_t(int(1631485925)), kb31_t(int(1769465918)),
    kb31_t(int(1176959481)), kb31_t(int(993716862)),  kb31_t(int(1476268228)),
    kb31_t(int(694330681)),  kb31_t(int(1496260499)), kb31_t(int(151699437)),
    kb31_t(int(243757824)),  kb31_t(int(1153263552)), kb31_t(int(2053857903)),
    kb31_t(int(1068907386)), kb31_t(int(432890653)),  kb31_t(int(869988362)),
    kb31_t(int(577483972)),  kb31_t(int(241947554)),  kb31_t(int(1077088936)),
    kb31_t(int(1278564639)), kb31_t(int(761580034)),  kb31_t(int(369821183)),
    kb31_t(int(424492669)),  kb31_t(int(734110974)),  kb31_t(int(588519974)),
    kb31_t(int(1550896965)), kb31_t(int(122095219)),  kb31_t(int(1794200405)),
    kb31_t(int(344761547)),  kb31_t(int(272699452)),  kb31_t(int(1921261071)),
    kb31_t(int(1685734502)), kb31_t(int(1314948045)), kb31_t(int(1480167281)),
    kb31_t(int(627207716)),  kb31_t(int(1920096430)), kb31_t(int(1643341432)),
    kb31_t(int(321966147)),  kb31_t(int(1002663787)), kb31_t(int(957594283)),
    kb31_t(int(2006327898)), kb31_t(int(478574217)),  kb31_t(int(454330862)),
    kb31_t(int(1912239514)), kb31_t(int(1959193564)), kb31_t(int(1568968198)),
    kb31_t(int(85116580)),   kb31_t(int(1778668643)), kb31_t(int(198536120)),
    kb31_t(int(776401386)),  kb31_t(int(743948149)),  kb31_t(int(1556664690)),
    kb31_t(int(1249955830)), kb31_t(int(176929967)),  kb31_t(int(786154713)),
    kb31_t(int(1228465848)), kb31_t(int(460163803)),  kb31_t(int(1558478083)),
    kb31_t(int(1246749527)), kb31_t(int(82514981)),   kb31_t(int(839795418)),
    kb31_t(int(407666120)),  kb31_t(int(151151004)),  kb31_t(int(1767467966)),
    kb31_t(int(186950929)),  kb31_t(int(1778575461)), kb31_t(int(957554328)),
    kb31_t(int(1199254557)), kb31_t(int(1502510162)), kb31_t(int(36309042)),
    kb31_t(int(725288782)),  kb31_t(int(589424479)),  kb31_t(int(659954915)),
    kb31_t(int(548667879)),

};

__constant__ constexpr const kb31_t dummy_x[11] = {
    kb31_t(int(0x2718281U)),
    kb31_t(int(0x8284590U)),
    kb31_t(int(0x4523536U)),
    kb31_t(int(0x0287471U)),
    kb31_t(int(0x3526624U)),
    kb31_t(int(0x9775724U)),
    kb31_t(int(0x7093699U)),
    kb31_t(int(0x9595749U)),
    kb31_t(int(0x6696762U)),
    kb31_t(int(0x7724076U)),
    kb31_t(int(0x6303535U))};
__constant__ constexpr const kb31_t dummy_y[11] = {
    kb31_t(int(508122638U)),
    kb31_t(int(443397504U)),
    kb31_t(int(360417450U)),
    kb31_t(int(748654000U)),
    kb31_t(int(1189835647U)),
    kb31_t(int(1060578106U)),
    kb31_t(int(168373229U)),
    kb31_t(int(1302701213U)),
    kb31_t(int(974128092U)),
    kb31_t(int(50439427U)),
    kb31_t(int(1771066359U))};

__constant__ constexpr kb31_t start_x[11] = {
    kb31_t(int(0x1414213U)),
    kb31_t(int(0x5623730U)),
    kb31_t(int(0x9504880U)),
    kb31_t(int(0x1688724U)),
    kb31_t(int(0x2096980U)),
    kb31_t(int(0x7856967U)),
    kb31_t(int(0x1875376U)),
    kb31_t(int(0x9480731U)),
    kb31_t(int(0x7667973U)),
    kb31_t(int(0x7990732U)),
    kb31_t(int(0x4784621U))};
__constant__ constexpr kb31_t start_y[11] = {
    kb31_t(int(491114466U)),
    kb31_t(int(530998485U)),
    kb31_t(int(730807471U)),
    kb31_t(int(1090550908U)),
    kb31_t(int(883153419U)),
    kb31_t(int(697213721U)),
    kb31_t(int(1412361308U)),
    kb31_t(int(14526345U)),
    kb31_t(int(2047891173U)),
    kb31_t(int(1845228327U)),
    kb31_t(int(1530060591U))};

#endif

// TODO: C++ constants.
#ifndef __CUDA_ARCH__
static constexpr const kb31_t frobenius_const[121] = {
    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(2025417383)),
    kb31_t(int(893097478)),  kb31_t(int(1055628524)), kb31_t(int(371097743)),
    kb31_t(int(783080652)),  kb31_t(int(551873919)),  kb31_t(int(975447372)),
    kb31_t(int(1911661058)), kb31_t(int(1120315597)), kb31_t(int(725228131)),
    kb31_t(int(23163591)),   kb31_t(int(1581543646)), kb31_t(int(158092737)),
    kb31_t(int(1489596180)), kb31_t(int(1551471068)), kb31_t(int(926804122)),
    kb31_t(int(63707281)),   kb31_t(int(23346543)),   kb31_t(int(1116413767)),
    kb31_t(int(591320917)),  kb31_t(int(2072388627)), kb31_t(int(1015712515)),
    kb31_t(int(1194804571)), kb31_t(int(1884532305)), kb31_t(int(1292303215)),
    kb31_t(int(1269684825)), kb31_t(int(485809967)),  kb31_t(int(833633853)),
    kb31_t(int(1448191035)), kb31_t(int(846994740)),  kb31_t(int(264429532)),
    kb31_t(int(1662837346)), kb31_t(int(35441895)),   kb31_t(int(994447934)),
    kb31_t(int(165371227)),  kb31_t(int(580730238)),  kb31_t(int(17145763)),
    kb31_t(int(240115926)),  kb31_t(int(349032602)),  kb31_t(int(385905187)),
    kb31_t(int(853195904)),  kb31_t(int(1460929421)), kb31_t(int(1361533526)),
    kb31_t(int(974417057)),  kb31_t(int(2056095028)), kb31_t(int(123127816)),
    kb31_t(int(425767134)),  kb31_t(int(1252524114)), kb31_t(int(1835872568)),
    kb31_t(int(220048765)),  kb31_t(int(344782800)),  kb31_t(int(1024718680)),
    kb31_t(int(15294755)),   kb31_t(int(1415857220)), kb31_t(int(655626439)),
    kb31_t(int(1850160005)), kb31_t(int(1744716748)), kb31_t(int(545496542)),
    kb31_t(int(1311482111)), kb31_t(int(12507445)),   kb31_t(int(1362334873)),
    kb31_t(int(33338483)),   kb31_t(int(1388623653)), kb31_t(int(738392811)),
    kb31_t(int(1542688575)), kb31_t(int(1084459302)), kb31_t(int(1029086899)),
    kb31_t(int(1337633126)), kb31_t(int(1073803597)), kb31_t(int(1187824848)),
    kb31_t(int(705027526)),  kb31_t(int(1457533425)), kb31_t(int(1039188683)),
    kb31_t(int(548260143)),  kb31_t(int(964943025)),  kb31_t(int(33651000)),
    kb31_t(int(1179867128)), kb31_t(int(2120592496)), kb31_t(int(87575077)),
    kb31_t(int(380995787)),  kb31_t(int(128216660)),  kb31_t(int(1730135007)),
    kb31_t(int(1805601091)), kb31_t(int(1018987890)), kb31_t(int(2055795483)),
    kb31_t(int(1026497087)), kb31_t(int(1542823442)), kb31_t(int(897121768)),
    kb31_t(int(1797271125)), kb31_t(int(912911343)),  kb31_t(int(262587762)),
    kb31_t(int(1446298999)), kb31_t(int(181334878)),  kb31_t(int(2087063105)),
    kb31_t(int(689086289)),  kb31_t(int(1912172147)), kb31_t(int(1547638578)),
    kb31_t(int(645142558)),  kb31_t(int(669953569)),  kb31_t(int(848785415)),
    kb31_t(int(694072094)),  kb31_t(int(1139523815)), kb31_t(int(1933098011)),
    kb31_t(int(1598720436)), kb31_t(int(515058844)),  kb31_t(int(496240222)),
    kb31_t(int(818022721)),  kb31_t(int(655305502)),  kb31_t(int(1334631360)),
    kb31_t(int(26337853)),
};

static constexpr const kb31_t double_frobenius_const[121] = {
    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(1685847051)),
    kb31_t(int(904261052)),  kb31_t(int(1066803015)), kb31_t(int(1261406095)),
    kb31_t(int(1249273408)), kb31_t(int(1447572554)), kb31_t(int(1611478278)),
    kb31_t(int(1401311083)), kb31_t(int(1385924318)), kb31_t(int(1799228379)),
    kb31_t(int(353553836)),  kb31_t(int(329189335)),  kb31_t(int(2051178854)),
    kb31_t(int(1390642111)), kb31_t(int(494827536)),  kb31_t(int(1204941833)),
    kb31_t(int(1786481666)), kb31_t(int(391804141)),  kb31_t(int(1067725549)),
    kb31_t(int(662907792)),  kb31_t(int(1502462486)), kb31_t(int(1845214136)),
    kb31_t(int(2122821423)), kb31_t(int(1177996308)), kb31_t(int(620064637)),
    kb31_t(int(625695425)),  kb31_t(int(1245042992)), kb31_t(int(1731524106)),
    kb31_t(int(402468304)),  kb31_t(int(216598991)),  kb31_t(int(395779808)),
    kb31_t(int(341569302)),  kb31_t(int(1280158562)), kb31_t(int(1105364316)),
    kb31_t(int(204461167)),  kb31_t(int(2074643605)), kb31_t(int(675373114)),
    kb31_t(int(927721260)),  kb31_t(int(1631485925)), kb31_t(int(1769465918)),
    kb31_t(int(1176959481)), kb31_t(int(993716862)),  kb31_t(int(1476268228)),
    kb31_t(int(694330681)),  kb31_t(int(1496260499)), kb31_t(int(151699437)),
    kb31_t(int(243757824)),  kb31_t(int(1153263552)), kb31_t(int(2053857903)),
    kb31_t(int(1068907386)), kb31_t(int(432890653)),  kb31_t(int(869988362)),
    kb31_t(int(577483972)),  kb31_t(int(241947554)),  kb31_t(int(1077088936)),
    kb31_t(int(1278564639)), kb31_t(int(761580034)),  kb31_t(int(369821183)),
    kb31_t(int(424492669)),  kb31_t(int(734110974)),  kb31_t(int(588519974)),
    kb31_t(int(1550896965)), kb31_t(int(122095219)),  kb31_t(int(1794200405)),
    kb31_t(int(344761547)),  kb31_t(int(272699452)),  kb31_t(int(1921261071)),
    kb31_t(int(1685734502)), kb31_t(int(1314948045)), kb31_t(int(1480167281)),
    kb31_t(int(627207716)),  kb31_t(int(1920096430)), kb31_t(int(1643341432)),
    kb31_t(int(321966147)),  kb31_t(int(1002663787)), kb31_t(int(957594283)),
    kb31_t(int(2006327898)), kb31_t(int(478574217)),  kb31_t(int(454330862)),
    kb31_t(int(1912239514)), kb31_t(int(1959193564)), kb31_t(int(1568968198)),
    kb31_t(int(85116580)),   kb31_t(int(1778668643)), kb31_t(int(198536120)),
    kb31_t(int(776401386)),  kb31_t(int(743948149)),  kb31_t(int(1556664690)),
    kb31_t(int(1249955830)), kb31_t(int(176929967)),  kb31_t(int(786154713)),
    kb31_t(int(1228465848)), kb31_t(int(460163803)),  kb31_t(int(1558478083)),
    kb31_t(int(1246749527)), kb31_t(int(82514981)),   kb31_t(int(839795418)),
    kb31_t(int(407666120)),  kb31_t(int(151151004)),  kb31_t(int(1767467966)),
    kb31_t(int(186950929)),  kb31_t(int(1778575461)), kb31_t(int(957554328)),
    kb31_t(int(1199254557)), kb31_t(int(1502510162)), kb31_t(int(36309042)),
    kb31_t(int(725288782)),  kb31_t(int(589424479)),  kb31_t(int(659954915)),
    kb31_t(int(548667879)),
};

static constexpr kb31_t dummy_x[11] = {
    kb31_t(int(0x2718281)),
    kb31_t(int(0x8284590)),
    kb31_t(int(0x4523536)),
    kb31_t(int(0x0287471)),
    kb31_t(int(0x3526624)),
    kb31_t(int(0x9775724)),
    kb31_t(int(0x7093699)),
    kb31_t(int(0x9595749)),
    kb31_t(int(0x6696762)),
    kb31_t(int(0x7724076)),
    kb31_t(int(0x6303535))};
static constexpr kb31_t dummy_y[11] = {
    kb31_t(int(508122638)),
    kb31_t(int(443397504)),
    kb31_t(int(360417450)),
    kb31_t(int(748654000)),
    kb31_t(int(1189835647)),
    kb31_t(int(1060578106)),
    kb31_t(int(168373229)),
    kb31_t(int(1302701213)),
    kb31_t(int(974128092)),
    kb31_t(int(50439427)),
    kb31_t(int(1771066359))};

static constexpr kb31_t start_x[11] = {
    kb31_t(int(0x1414213)),
    kb31_t(int(0x5623730)),
    kb31_t(int(0x9504880)),
    kb31_t(int(0x1688724)),
    kb31_t(int(0x2096980)),
    kb31_t(int(0x7856967)),
    kb31_t(int(0x1875376)),
    kb31_t(int(0x9480731)),
    kb31_t(int(0x7667973)),
    kb31_t(int(0x7990732)),
    kb31_t(int(0x4784621))};
static constexpr kb31_t start_y[11] = {
    kb31_t(int(491114466)),
    kb31_t(int(530998485)),
    kb31_t(int(730807471)),
    kb31_t(int(1090550908)),
    kb31_t(int(883153419)),
    kb31_t(int(697213721)),
    kb31_t(int(1412361308)),
    kb31_t(int(14526345)),
    kb31_t(int(2047891173)),
    kb31_t(int(1845228327)),
    kb31_t(int(1530060591))};

#endif
} // namespace constants

class kb31_undecic_extension_t {
    // The value of KoalaBear undecic extension element.
  public:
    kb31_t value[11];
    static constexpr const kb31_t* frobenius_const = constants::frobenius_const;
    static constexpr const kb31_t* double_frobenius_const = constants::double_frobenius_const;

    FUN kb31_undecic_extension_t() {
        for (uintptr_t i = 0; i < 11; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    FUN kb31_undecic_extension_t(kb31_t value) {
        this->value[0] = value;
        for (uintptr_t i = 1; i < 11; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    FUN kb31_undecic_extension_t(kb31_t value[11]) {
        for (uintptr_t i = 0; i < 11; i++) {
            this->value[i] = value[i];
        }
    }

    FUN kb31_undecic_extension_t(const kb31_t value[11]) {
        for (uintptr_t i = 0; i < 11; i++) {
            this->value[i] = value[i];
        }
    }

    static FUN kb31_undecic_extension_t zero() { return kb31_undecic_extension_t(); }

    static FUN kb31_undecic_extension_t one() { return kb31_undecic_extension_t(kb31_t::one()); }

    static FUN kb31_undecic_extension_t two() { return kb31_undecic_extension_t(kb31_t::two()); }

    static FUN kb31_undecic_extension_t from_canonical_u32(uint32_t n) {
        return kb31_undecic_extension_t(kb31_t::from_canonical_u32(n));
    }

    FUN kb31_undecic_extension_t& operator+=(const kb31_t b) {
        value[0] += b;
        return *this;
    }

    friend FUN kb31_undecic_extension_t operator+(kb31_undecic_extension_t a, const kb31_t b) {
        return a += b;
    }

    FUN kb31_undecic_extension_t& operator+=(const kb31_undecic_extension_t b) {
        for (uintptr_t i = 0; i < 11; i++) {
            value[i] += b.value[i];
        }
        return *this;
    }

    friend FUN kb31_undecic_extension_t
    operator+(kb31_undecic_extension_t a, const kb31_undecic_extension_t b) {
        return a += b;
    }

    FUN kb31_undecic_extension_t& operator-=(const kb31_t b) {
        value[0] -= b;
        return *this;
    }

    friend FUN kb31_undecic_extension_t operator-(kb31_undecic_extension_t a, const kb31_t b) {
        return a -= b;
    }

    FUN kb31_undecic_extension_t& operator-=(const kb31_undecic_extension_t b) {
        for (uintptr_t i = 0; i < 11; i++) {
            value[i] -= b.value[i];
        }
        return *this;
    }

    friend FUN kb31_undecic_extension_t
    operator-(kb31_undecic_extension_t a, const kb31_undecic_extension_t b) {
        return a -= b;
    }

    FUN kb31_undecic_extension_t& operator*=(const kb31_t b) {
        for (uintptr_t i = 0; i < 11; i++) {
            value[i] *= b;
        }
        return *this;
    }

    friend FUN kb31_undecic_extension_t operator*(kb31_undecic_extension_t a, const kb31_t b) {
        return a *= b;
    }

    FUN kb31_undecic_extension_t& operator*=(const kb31_undecic_extension_t b) {
        {
            kb31_t res[21] = {};
            for (uintptr_t i = 0; i < 21; i++) {
                res[i] = kb31_t::zero();
            }
            for (uintptr_t i = 0; i < 11; i++) {
                for (uintptr_t j = 0; j < 11; j++) {
                    res[i + j] += value[i] * b.value[j];
                }
            }
            for (uintptr_t i = 11; i < 21; i++) {
                res[i - 11] += res[i] * kb31_t::from_canonical_u32(5);
                res[i - 10] += res[i] * kb31_t::from_canonical_u32(5);
            }
            for (uintptr_t i = 0; i < 11; i++) {
                value[i] = res[i];
            }
        }
        return *this;
    }

    friend FUN kb31_undecic_extension_t
    operator*(kb31_undecic_extension_t a, const kb31_undecic_extension_t b) {
        return a *= b;
    }

    FUN bool operator==(const kb31_undecic_extension_t rhs) const {
        for (uintptr_t i = 0; i < 11; i++) {
            if (value[i] != rhs.value[i]) {
                return false;
            }
        }
        return true;
    }

    FUN kb31_undecic_extension_t frobenius() const {
        kb31_t res[11] = {};
        res[0] = value[0];
        for (uintptr_t i = 1; i < 11; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 1; i < 11; i++) {
            for (uintptr_t j = 0; j < 11; j++) {
                res[j] += value[i] * frobenius_const[11 * i + j];
            }
        }
        return kb31_undecic_extension_t(res);
    }

    FUN kb31_undecic_extension_t double_frobenius() const {
        kb31_t res[11] = {};
        res[0] = value[0];
        for (uintptr_t i = 1; i < 11; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 1; i < 11; i++) {
            for (uintptr_t j = 0; j < 11; j++) {
                res[j] += value[i] * double_frobenius_const[11 * i + j];
            }
        }
        return kb31_undecic_extension_t(res);
    }

    FUN kb31_undecic_extension_t pow_r_1() const {
        kb31_undecic_extension_t base = frobenius();
        base *= double_frobenius();
        kb31_undecic_extension_t base_p2 = base.double_frobenius();
        kb31_undecic_extension_t base_p4 = base_p2.double_frobenius();
        kb31_undecic_extension_t base_p6 = base_p4.double_frobenius();
        kb31_undecic_extension_t base_p8 = base_p6.double_frobenius();
        return base * base_p2 * base_p4 * base_p6 * base_p8;
    }

    FUN kb31_t pow_r() const {
        kb31_undecic_extension_t pow_r1 = pow_r_1();
        kb31_undecic_extension_t pow_r = pow_r1 * *this;
        return pow_r.value[0];
    }

    FUN kb31_undecic_extension_t reciprocal() const {
        kb31_undecic_extension_t pow_r1 = pow_r_1();
        kb31_undecic_extension_t pow_r = pow_r1 * *this;
        return pow_r1 * pow_r.value[0].reciprocal();
    }

    friend FUN kb31_undecic_extension_t
    operator/(kb31_undecic_extension_t a, kb31_undecic_extension_t b) {
        return a * b.reciprocal();
    }

    FUN kb31_undecic_extension_t& operator/=(const kb31_undecic_extension_t a) {
        return *this *= a.reciprocal();
    }

    FUN kb31_undecic_extension_t sqrt(kb31_t pow_r) const {
        if (*this == kb31_undecic_extension_t::zero()) {
            return *this;
        }

        kb31_undecic_extension_t n_iter = *this;
        kb31_undecic_extension_t n_power = *this;
        for (uintptr_t i = 1; i < 30; i++) {
            n_iter *= n_iter;
            if (i >= 23) {
                n_power *= n_iter;
            }
        }

        kb31_undecic_extension_t n_frobenius = n_power.frobenius();
        kb31_undecic_extension_t denominator = n_frobenius;

        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        denominator *= *this;

        kb31_t base = pow_r.reciprocal();
        kb31_t g = kb31_t::from_canonical_u32(3);
        kb31_t a = kb31_t::one();
        kb31_t nonresidue = kb31_t::one() - base;

        while (true) {
            // The hard-coded constant is (p-1)/2.
            kb31_t is_square = nonresidue ^ ((kb31_t::MOD - 1) >> 1);
            if (is_square != kb31_t::one()) {
                break;
            }
            a *= g;
            nonresidue = a.square() - base;
        }

        bb31_cipolla_t x = bb31_cipolla_t(a, kb31_t::one());
        x = x.pow((kb31_t::MOD + 1) >> 1, nonresidue);

        kb31_undecic_extension_t result = denominator * x.real;

        // assert(result*result == *this);

        return result;
    }

    FUN kb31_undecic_extension_t curve_formula() const {
        kb31_undecic_extension_t result = *this * *this * *this;
        result += *this;
        result.value[1] += kb31_t::from_canonical_u32(19);
        return result;
    }

    FUN bool is_receive() const {
        uint32_t limb = value[6].as_canonical_u32();
        return 1 <= limb && limb <= 63 * (1 << 24);
    }

    FUN bool is_send() const {
        uint32_t limb = value[6].as_canonical_u32();
        return kb31_t::MOD - 63 * (1 << 24) <= limb && limb <= (kb31_t::MOD - 1);
    }

    FUN bool is_exception() const { 
        uint32_t limb = value[6].as_canonical_u32();
        return limb == 0 || (63 * (1 << 24) < limb && limb < kb31_t::MOD - 63 * (1 << 24)); 
    }
};

class bb31_undecic_curve_t {
  public:
    kb31_undecic_extension_t x;
    kb31_undecic_extension_t y;

    static constexpr const kb31_t* dummy_x = constants::dummy_x;
    static constexpr const kb31_t* dummy_y = constants::dummy_y;
    static constexpr const kb31_t* start_x = constants::start_x;
    static constexpr const kb31_t* start_y = constants::start_y;

    FUN bb31_undecic_curve_t() {
        this->x = kb31_undecic_extension_t::zero();
        this->y = kb31_undecic_extension_t::zero();
    }

    FUN bb31_undecic_curve_t(kb31_undecic_extension_t x, kb31_undecic_extension_t y) {
        this->x = x;
        this->y = y;
    }

    FUN bb31_undecic_curve_t(kb31_t value[22]) {
        for (uintptr_t i = 0; i < 11; i++) {
            this->x.value[i] = value[i];
        }
        for (uintptr_t i = 0; i < 11; i++) {
            this->y.value[i] = value[i + 11];
        }
    }

    FUN bb31_undecic_curve_t(kb31_t value_x[11], kb31_t value_y[11]) {
        for (uintptr_t i = 0; i < 11; i++) {
            this->x.value[i] = value_x[i];
            this->y.value[i] = value_y[i];
        }
    }

    static FUN bb31_undecic_curve_t dummy_point() {
        kb31_undecic_extension_t x;
        kb31_undecic_extension_t y;
        for (uintptr_t i = 0; i < 11; i++) {
            x.value[i] = dummy_x[i];
            y.value[i] = dummy_y[i];
        }
        return bb31_undecic_curve_t(x, y);
    }

    static FUN bb31_undecic_curve_t start_point() {
        kb31_undecic_extension_t x;
        kb31_undecic_extension_t y;
        for (uintptr_t i = 0; i < 11; i++) {
            x.value[i] = start_x[i];
            y.value[i] = start_y[i];
        }
        return bb31_undecic_curve_t(x, y);
    }

    FUN bool is_infinity() const {
        return x == kb31_undecic_extension_t::zero() && y == kb31_undecic_extension_t::zero();
    }

    FUN bb31_undecic_curve_t& operator+=(const bb31_undecic_curve_t b) {
        if (b.is_infinity()) {
            return *this;
        }
        if (is_infinity()) {
            x = b.x;
            y = b.y;
            return *this;
        }

        kb31_undecic_extension_t x_diff = b.x - x;
        if (x_diff == kb31_undecic_extension_t::zero()) {
            if (y == b.y) {
                kb31_undecic_extension_t y2 = y + y;
                kb31_undecic_extension_t x2 = x * x;
                kb31_undecic_extension_t slope =
                    (x2 + x2 + x2 + kb31_t::one()) / y2;
                kb31_undecic_extension_t result_x = slope * slope - x - x;
                kb31_undecic_extension_t result_y = slope * (x - result_x) - y;
                x = result_x;
                y = result_y;
                return *this;
            } else {
                x = kb31_undecic_extension_t::zero();
                y = kb31_undecic_extension_t::zero();
                return *this;
            }
        } else {
            kb31_undecic_extension_t slope = (b.y - y) / x_diff;
            kb31_undecic_extension_t new_x = slope * slope - x - b.x;
            y = slope * (x - new_x) - y;
            x = new_x;
            return *this;
        }
    }

    friend FUN bb31_undecic_curve_t operator+(bb31_undecic_curve_t a, const bb31_undecic_curve_t b) {
        return a += b;
    }

    static FUN kb31_undecic_extension_t sum_checker_x(
        const bb31_undecic_curve_t& p1,
        const bb31_undecic_curve_t& p2,
        const bb31_undecic_curve_t& p3) {
        kb31_undecic_extension_t x_diff = p2.x - p1.x;
        kb31_undecic_extension_t y_diff = p2.y - p1.y;
        return (p1.x + p2.x + p3.x) * x_diff * x_diff - y_diff * y_diff;
    }
};

class bb31_undecic_digest_t {
  public:
    bb31_undecic_curve_t point;

    FUN bb31_undecic_digest_t() { this->point = bb31_undecic_curve_t(); }

    FUN bb31_undecic_digest_t(kb31_t value[22]) { this->point = bb31_undecic_curve_t(value); }

    FUN bb31_undecic_digest_t(kb31_undecic_extension_t x, kb31_undecic_extension_t y) {
        this->point = bb31_undecic_curve_t(x, y);
    }

    FUN bb31_undecic_digest_t(bb31_undecic_curve_t point) { this->point = point; }
};
