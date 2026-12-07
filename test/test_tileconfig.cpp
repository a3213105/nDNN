#include <iostream>
#include <cstdint>
#include <cstring>

#pragma pack(push, 1)
struct tileconfig_t {
    uint8_t palette_id;
    uint8_t startRow;
    uint8_t reserved[14];
    uint16_t colb[16];
    uint8_t rows[16];
};
#pragma pack(pop)

int main() {
    std::cout << "sizeof(tileconfig_t) = " << sizeof(tileconfig_t) << std::endl;
    std::cout << "offset of palette_id = " << offsetof(tileconfig_t, palette_id) << std::endl;
    std::cout << "offset of startRow = " << offsetof(tileconfig_t, startRow) << std::endl;
    std::cout << "offset of reserved = " << offsetof(tileconfig_t, reserved) << std::endl;
    std::cout << "offset of colb = " << offsetof(tileconfig_t, colb) << std::endl;
    std::cout << "offset of rows = " << offsetof(tileconfig_t, rows) << std::endl;
    
    tileconfig_t tc = {};
    std::memset(&tc, 0, sizeof(tc));
    tc.palette_id = 1;
    tc.startRow = 0;
    for (int i = 0; i < 8; ++i) {
        tc.colb[i] = 64;
        tc.rows[i] = 16;
    }
    
    std::cout << "\nTile configuration:" << std::endl;
    std::cout << "palette_id = " << (int)tc.palette_id << std::endl;
    std::cout << "startRow = " << (int)tc.startRow << std::endl;
    for (int i = 0; i < 8; ++i) {
        std::cout << "tile " << i << ": colb=" << tc.colb[i] << ", rows=" << (int)tc.rows[i] << std::endl;
    }
    
    return 0;
}
