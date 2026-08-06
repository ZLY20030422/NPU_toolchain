for i in $(seq 0 99)
do
    sh my_testcase.sh uint8_veu_vadd$i  UINT8_VEU_VADD_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vsub$i  UINT8_VEU_VSUB_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vmin$i  UINT8_VEU_VMIN_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vmax$i  UINT8_VEU_VMAX_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vredmin$i  UINT8_VEU_VREDMIN_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vredmax$i  UINT8_VEU_VREDMAX_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vand$i  UINT8_VEU_VAND_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vor$i  UINT8_VEU_VOR_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vxor$i  UINT8_VEU_VXOR_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vslideup$i  UINT8_VEU_VSLIDEUP_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vslidedown$i  UINT8_VEU_VSLIDEDOWN_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vmv$i  UINT8_VEU_VMV_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vssrl$i  UINT8_VEU_VSSRL_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vssra$i  UINT8_VEU_VSSRA_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vnclip$i  UINT8_VEU_VNCLIP_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vredsum$i  UINT8_VEU_VREDSUM_TEST_ID=$i VTYPE_UINT8
    sh my_testcase.sh uint8_veu_vmul$i  UINT8_VEU_VMUL_TEST_ID=$i VTYPE_UINT8
# done

# for i in $(seq 0 9)
# do
    sh my_testcase.sh uint16_veu_vadd$i  UINT16_VEU_VADD_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vsub$i  UINT16_VEU_VSUB_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vmin$i  UINT16_VEU_VMIN_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vmax$i  UINT16_VEU_VMAX_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vredmin$i  UINT16_VEU_VREDMIN_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vredmax$i  UINT16_VEU_VREDMAX_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vand$i  UINT16_VEU_VAND_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vor$i  UINT16_VEU_VOR_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vxor$i  UINT16_VEU_VXOR_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vslideup$i  UINT16_VEU_VSLIDEUP_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vslidedown$i  UINT16_VEU_VSLIDEDOWN_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vmv$i  UINT16_VEU_VMV_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vssrl$i  UINT16_VEU_VSSRL_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vssra$i  UINT16_VEU_VSSRA_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vnclip$i  UINT16_VEU_VNCLIP_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vredsum$i  UINT16_VEU_VREDSUM_TEST_ID=$i VTYPE_UINT16
    sh my_testcase.sh uint16_veu_vmul$i  UINT16_VEU_VMUL_TEST_ID=$i VTYPE_UINT16
# done

# for i in $(seq 0 9)
# do
    sh my_testcase.sh int8_veu_vadd$i  INT8_VEU_VADD_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vsub$i  INT8_VEU_VSUB_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vmin$i  INT8_VEU_VMIN_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vmax$i  INT8_VEU_VMAX_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vredmin$i  INT8_VEU_VREDMIN_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vredmax$i  INT8_VEU_VREDMAX_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vand$i  INT8_VEU_VAND_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vor$i  INT8_VEU_VOR_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vxor$i  INT8_VEU_VXOR_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vslideup$i  INT8_VEU_VSLIDEUP_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vslidedown$i  INT8_VEU_VSLIDEDOWN_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vmv$i  INT8_VEU_VMV_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vssrl$i  INT8_VEU_VSSRL_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vssra$i  INT8_VEU_VSSRA_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vnclip$i  INT8_VEU_VNCLIP_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vredsum$i  INT8_VEU_VREDSUM_TEST_ID=$i VTYPE_INT8
    sh my_testcase.sh int8_veu_vmul$i  INT8_VEU_VMUL_TEST_ID=$i VTYPE_INT8
# done

# for i in $(seq 0 9)
# do
    sh my_testcase.sh int16_veu_vadd$i  INT16_VEU_VADD_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vsub$i  INT16_VEU_VSUB_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vmin$i  INT16_VEU_VMIN_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vmax$i  INT16_VEU_VMAX_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vredmin$i  INT16_VEU_VREDMIN_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vredmax$i  INT16_VEU_VREDMAX_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vand$i  INT16_VEU_VAND_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vor$i  INT16_VEU_VOR_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vxor$i  INT16_VEU_VXOR_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vslideup$i  INT16_VEU_VSLIDEUP_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vslidedown$i  INT16_VEU_VSLIDEDOWN_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vmv$i  INT16_VEU_VMV_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vssrl$i  INT16_VEU_VSSRL_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vssra$i  INT16_VEU_VSSRA_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vnclip$i  INT16_VEU_VNCLIP_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vredsum$i  INT16_VEU_VREDSUM_TEST_ID=$i VTYPE_INT16
    sh my_testcase.sh int16_veu_vmul$i  INT16_VEU_VMUL_TEST_ID=$i VTYPE_INT16
done




#if defined(UINT8_VEU_VADD_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vadd.h"        
#elif defined(UINT8_VEU_VSUB_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vsub.h"        
#elif defined(UINT8_VEU_VMIN_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vmin.h"        
#elif defined(UINT8_VEU_VMAX_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vmax.h"        
#elif defined(UINT8_VEU_VREDMIN_TEST_ID)      
    #include "veu_benchmark_testdata_uint8_veu_vredmin.h"     
#elif defined(UINT8_VEU_VREDMAX_TEST_ID)      
    #include "veu_benchmark_testdata_uint8_veu_vredmax.h"     
#elif defined(UINT8_VEU_VAND_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vand.h"        
#elif defined(UINT8_VEU_VOR_TEST_ID)          
    #include "veu_benchmark_testdata_uint8_veu_vor.h"         
#elif defined(UINT8_VEU_VXOR_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vxor.h"        
#elif defined(UINT8_VEU_VSLIDEUP_TEST_ID)     
    #include "veu_benchmark_testdata_uint8_veu_vslideup.h"    
#elif defined(UINT8_VEU_VSLIDEDOWN_TEST_ID)   
    #include "veu_benchmark_testdata_uint8_veu_vslidedown.h"  
#elif defined(UINT8_VEU_VMV_TEST_ID)          
    #include "veu_benchmark_testdata_uint8_veu_vmv.h"         
#elif defined(UINT8_VEU_VSSRL_TEST_ID)        
    #include "veu_benchmark_testdata_uint8_veu_vssrl.h"       
#elif defined(UINT8_VEU_VSSRA_TEST_ID)        
    #include "veu_benchmark_testdata_uint8_veu_vssra.h"       
#elif defined(UINT8_VEU_VNCLIP_TEST_ID)       
    #include "veu_benchmark_testdata_uint8_veu_vnclip.h"      
#elif defined(UINT8_VEU_VREDSUM_TEST_ID)      
    #include "veu_benchmark_testdata_uint8_veu_vredsum.h"     
#elif defined(UINT8_VEU_VMUL_TEST_ID)         
    #include "veu_benchmark_testdata_uint8_veu_vmul.h"        
#elif defined(UINT16_VEU_VADD_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vadd.h"       
#elif defined(UINT16_VEU_VSUB_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vsub.h"       
#elif defined(UINT16_VEU_VMIN_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vmin.h"       
#elif defined(UINT16_VEU_VMAX_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vmax.h"       
#elif defined(UINT16_VEU_VREDMIN_TEST_ID)     
    #include "veu_benchmark_testdata_uint16_veu_vredmin.h"    
#elif defined(UINT16_VEU_VREDMAX_TEST_ID)     
    #include "veu_benchmark_testdata_uint16_veu_vredmax.h"    
#elif defined(UINT16_VEU_VAND_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vand.h"       
#elif defined(UINT16_VEU_VOR_TEST_ID)         
    #include "veu_benchmark_testdata_uint16_veu_vor.h"        
#elif defined(UINT16_VEU_VXOR_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vxor.h"       
#elif defined(UINT16_VEU_VSLIDEUP_TEST_ID)    
    #include "veu_benchmark_testdata_uint16_veu_vslideup.h"   
#elif defined(UINT16_VEU_VSLIDEDOWN_TEST_ID)  
    #include "veu_benchmark_testdata_uint16_veu_vslidedown.h" 
#elif defined(UINT16_VEU_VMV_TEST_ID)         
    #include "veu_benchmark_testdata_uint16_veu_vmv.h"        
#elif defined(UINT16_VEU_VSSRL_TEST_ID)       
    #include "veu_benchmark_testdata_uint16_veu_vssrl.h"      
#elif defined(UINT16_VEU_VSSRA_TEST_ID)       
    #include "veu_benchmark_testdata_uint16_veu_vssra.h"      
#elif defined(UINT16_VEU_VNCLIP_TEST_ID)      
    #include "veu_benchmark_testdata_uint16_veu_vnclip.h"     
#elif defined(UINT16_VEU_VREDSUM_TEST_ID)     
    #include "veu_benchmark_testdata_uint16_veu_vredsum.h"    
#elif defined(UINT16_VEU_VMUL_TEST_ID)        
    #include "veu_benchmark_testdata_uint16_veu_vmul.h"       
#elif defined(INT8_VEU_VADD_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vadd.h"         
#elif defined(INT8_VEU_VSUB_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vsub.h"         
#elif defined(INT8_VEU_VMIN_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vmin.h"         
#elif defined(INT8_VEU_VMAX_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vmax.h"         
#elif defined(INT8_VEU_VREDMIN_TEST_ID)       
    #include "veu_benchmark_testdata_int8_veu_vredmin.h"      
#elif defined(INT8_VEU_VREDMAX_TEST_ID)       
    #include "veu_benchmark_testdata_int8_veu_vredmax.h"      
#elif defined(INT8_VEU_VAND_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vand.h"         
#elif defined(INT8_VEU_VOR_TEST_ID)           
    #include "veu_benchmark_testdata_int8_veu_vor.h"          
#elif defined(INT8_VEU_VXOR_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vxor.h"         
#elif defined(INT8_VEU_VSLIDEUP_TEST_ID)      
    #include "veu_benchmark_testdata_int8_veu_vslideup.h"     
#elif defined(INT8_VEU_VSLIDEDOWN_TEST_ID)    
    #include "veu_benchmark_testdata_int8_veu_vslidedown.h"   
#elif defined(INT8_VEU_VMV_TEST_ID)           
    #include "veu_benchmark_testdata_int8_veu_vmv.h"          
#elif defined(INT8_VEU_VSSRL_TEST_ID)         
    #include "veu_benchmark_testdata_int8_veu_vssrl.h"        
#elif defined(INT8_VEU_VSSRA_TEST_ID)         
    #include "veu_benchmark_testdata_int8_veu_vssra.h"        
#elif defined(INT8_VEU_VNCLIP_TEST_ID)        
    #include "veu_benchmark_testdata_int8_veu_vnclip.h"       
#elif defined(INT8_VEU_VREDSUM_TEST_ID)       
    #include "veu_benchmark_testdata_int8_veu_vredsum.h"      
#elif defined(INT8_VEU_VMUL_TEST_ID)          
    #include "veu_benchmark_testdata_int8_veu_vmul.h"         
#elif defined(INT16_VEU_VADD_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vadd.h"        
#elif defined(INT16_VEU_VSUB_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vsub.h"        
#elif defined(INT16_VEU_VMIN_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vmin.h"        
#elif defined(INT16_VEU_VMAX_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vmax.h"        
#elif defined(INT16_VEU_VREDMIN_TEST_ID)      
    #include "veu_benchmark_testdata_int16_veu_vredmin.h"     
#elif defined(INT16_VEU_VREDMAX_TEST_ID)      
    #include "veu_benchmark_testdata_int16_veu_vredmax.h"     
#elif defined(INT16_VEU_VAND_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vand.h"        
#elif defined(INT16_VEU_VOR_TEST_ID)          
    #include "veu_benchmark_testdata_int16_veu_vor.h"         
#elif defined(INT16_VEU_VXOR_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vxor.h"        
#elif defined(INT16_VEU_VSLIDEUP_TEST_ID)     
    #include "veu_benchmark_testdata_int16_veu_vslideup.h"    
#elif defined(INT16_VEU_VSLIDEDOWN_TEST_ID)   
    #include "veu_benchmark_testdata_int16_veu_vslidedown.h"  
#elif defined(INT16_VEU_VMV_TEST_ID)          
    #include "veu_benchmark_testdata_int16_veu_vmv.h"         
#elif defined(INT16_VEU_VSSRL_TEST_ID)        
    #include "veu_benchmark_testdata_int16_veu_vssrl.h"       
#elif defined(INT16_VEU_VSSRA_TEST_ID)        
    #include "veu_benchmark_testdata_int16_veu_vssra.h"       
#elif defined(INT16_VEU_VNCLIP_TEST_ID)       
    #include "veu_benchmark_testdata_int16_veu_vnclip.h"      
#elif defined(INT16_VEU_VREDSUM_TEST_ID)      
    #include "veu_benchmark_testdata_int16_veu_vredsum.h"     
#elif defined(INT16_VEU_VMUL_TEST_ID)         
    #include "veu_benchmark_testdata_int16_veu_vmul.h"        
#else
  #include "veu_benchmark_testdata.h"
#endif