%skeleton "lalr1.cc" // -*- C++ -*-
%require "3.8"

%define api.token.constructor
//%define parse.trace
%define api.parser.class { Parser }
%parse-param { PContext &pctx }
%define parse.error verbose
%define parse.assert
%define api.namespace { Choreo }
%locations
%define api.location.type {Choreo::location}

// guard the conflict count
%expect 0

// code is placed to the generated header
%code requires {

#include "loc.hpp"
#include <string>
#include <fstream>

namespace Choreo { class Scanner; }

template<typename T>
struct SymbolWithInitVal {
  std::string name;
  T init_val;
  SymbolWithInitVal(const std::string & n, T i) : name(n), init_val(i) {}
};

class PContext {
private:
  size_t error_count = 0;
  bool legacy_vec_syntax = true;

public:
  size_t GetErrorCount() { return error_count; }
  bool HasError() { return error_count > 0; }
  void recordError() { error_count++; }
  bool LegacyVecSyntax() const { return legacy_vec_syntax; }
  void SetLegacyVecSyntax(bool value) { legacy_vec_syntax = value; }
};

namespace Choreo {
  void info(const location &loc , const std::string &message);
}

} // %code requires

%code requires {
#include "types.hpp"

struct PLAnnotation {
  Choreo::ParallelLevel level;
  std::string device_target;
  bool cooperative = false;
  PLAnnotation() : level(Choreo::ParallelLevel::NONE) {}
  PLAnnotation(Choreo::ParallelLevel l) : level(l) {}
  PLAnnotation(Choreo::ParallelLevel l, const std::string& dt)
      : level(l), device_target(dt) {}
  PLAnnotation(Choreo::ParallelLevel l, const std::string& dt, bool c)
      : level(l), device_target(dt), cooperative(c) {}
};

namespace Choreo { namespace AST { struct MultiValues; struct Expr; } }

struct PBAttributes {
  std::shared_ptr<Choreo::AST::MultiValues> launch_bounds;
  std::shared_ptr<Choreo::AST::Expr> maxnreg;
  std::vector<std::string> target_function_attributes;
};

} // %code requires

// inject into Parser class
%code provides {
} // %code provide

// go into the generated source file
%code top {

#include <stdio.h>
#include <iostream>
#include <string>
#include <cstring>
#include <memory>
#include "ast.hpp"
#include "choreo_template.hpp"
#include "static_check_info.hpp"
#include "symtab.hpp"
#include "scanner.hpp"

using namespace Choreo;

extern char* yytext;
extern location loc;

extern AST::Program root;
extern Choreo::SymbolTable symtab;

static inline bool should_use_colors() {
  return color::stderrHasColor();
}
static const char* color_red = color::kRed;
static const char* color_blue = color::kBlue;
static const char* color_reset = color::kReset;


static Parser::symbol_type yylex(Scanner &scanner) {
  return scanner.get_next_token();
}

// The explicit-length vector syntax addresses a scalar element and
// vectorizes the trailing coordinate. Internally this is represented with
// the existing vector-index DataAccess form so the target memory planners
// and their legacy compatibility path are shared.
static AST::ptr<AST::DataAccess>
VectorizeLastCoordinate(AST::ptr<AST::DataAccess> access,
                        AST::ptr<AST::Expr> width, const location &loc) {
  if (!access || !access->indices || access->indices->Count() == 0)
    return access;
  auto last = access->indices->Count() - 1;
  auto base = cast<AST::Expr>(access->indices->ValueAt(last));
  auto lane = AST::Make<AST::VectorIndex>(loc, width);
  auto lane_expr = AST::Make<AST::Expr>(loc, lane);
  auto indexed = AST::Make<AST::Expr>(loc, "+", base, lane_expr);
  access->indices->SetValueAt(last, indexed);
  return access;
}

// The flag is used to disambiguate syntax sugar:
//
//   a {(0), (1), 3} represents { a(0), a(1), 3 }
//
// where:
//
//   {(0), (1), 3} represents {0, 1, 3}
//
static bool parsing_derivation_decl = false;
static bool parsing_paren_as_index = false;
static bool ignore_fndata = false;

std::pair<ptr<AST::Identifier>, ptr<AST::MultiValues>> ElementMultiValues(const ptr<AST::Expr>&);
std::set<std::string> paraby_symbols;

inline const ptr<AST::MultiValues> DeSugerDimensions(const ptr<AST::MultiValues> &, bool = true, bool = false);
inline const ptr<AST::MultiValues> UBoundAll(const ptr<AST::MultiValues> &, bool = false);

} // %code top

%{
#include <stdio.h>
extern int yylex();
%}

// make yylex() expects one parameter of type 'Choreo::Scanner &'
%lex-param { Choreo::Scanner &scanner  }
// make yyparse() expects one parameter of type 'Choreo::Scanner &'.
%parse-param { Choreo::Scanner &scanner  }

%token
  ASSIGN  "="
  MINUS   "-"
  MMINUS  "--"
  PLUS    "+"
  PPLUS   "++"
  STAR    "*"
  SLASH   "/"
  PECET   "%"
  LPAREN  "("
  RPAREN  ")"
  LBRACE  "{"
  RBRACE  "}"
  LBRAKT  "["
  RBRAKT  "]"
  COMMA   ","
  SEMCOL  ";"
  COL     ":"
  DCOLS   "::"
  DOT     "."
  LT      "<"
  GT      ">"
  EQ      "=="
  NE      "!="
  LE      "<="
  GE      ">="
  AND     "&&"
  OR      "||"
  NOT     "!"
  LSHIFT  "<<"
  RSHIFT  ">>"
  QES     "?"
  DQES    "??"
  TRANS   "=>"
  BIND    "<->"
  PIPE    "|"
  UBOUND  "#"
  AMP     "&"
  CARET   "^"
  TILDE   "~"
  UBPLUS  "#+"
  UBMINUS "#-"
  UBSTAR  "#*"
  UBSLASH "#/"
  UBPECET "#%"
  DONTCARE"_"
  CDIV    "cdiv"
  CHAIN   "after"
  INLCPP  "__cpp__"
;

// instead of union, using c++17 variant for terminal and non-terminals
%define api.value.type variant

// terminals
%token END 0 "end of file"
%token <char> CHAR
%token <int> NUM
%token <uint32_t> U32_LITERAL
%token <uint64_t> U64_LITERAL
/* %token <int32_t>  S32_LITERAL */  /* which is NUM */
%token <int64_t>  S64_LITERAL
%token <float> FPVAL
%token <double> DFPVAL
%token <char*> NULLPTR
%token <std::string> TRUE FALSE
%token <std::string> STRING VAL
%token <std::string> HOST_CODE DEVICE_CODE
%token <std::string> IDENTIFIER ATTR_CO DEVICE_EXPR
%token <std::string> CONST STATIC EXTERN INLINE ATTR_ID ATTRIBUTE SIGNED UNSIGNED TYPENAME DEVICE_TEMPLATE
// type related
%token <std::string> MDSPAN ITUPLE EVENT MUTABLE STREAM REMOVED_STAGE ALIGNAS
%token <Choreo::Storage> STORAGE
%token <Choreo::ParallelLevel> PBLEVEL
%token <Choreo::BaseType> F64 TF32 F32 F16 BF16 F8_E4M3 F8_E5M2 F8_UE4M3 F8_UE8M0 F6_E2M3 F6_E3M2 F4_E2M1
%token <Choreo::BaseType> BIN1 U1 U2 S2 U4 S4 U6 S6 U8 S8 U16 S16  U32 S32 U64 S64 BOOL VOID INT
// builtin operations
%token <std::string> DMA TMA COPY PAD TRANSPOSE NONE ASYNC FNSPAN FNDATA FNMDATA FNSPANAS VIEW FROM CHUNKAT CHUNK SUBSPAN MODSPAN SQZ ZFILL PROMOTE MULTICAST EVICT_FIRST EVICT_LAST STEP STRIDE AT WAIT CALL AUTO SELECT SWAP ROTATE SYNC BARRIER FENCE CHUNKINBOUND ASSERT TRIGGER PRINT PRINTLN SWIZZLE SPARSE SPLPAREN LAUNCHBOUNDS MAXNREG TARGET_NO_MEM_ALIAS_IN_VLDST_TAR TARGET_LOOP_ITERATOR_LESS_THAN_1024 TARGET_ENABLE_SOFTWARE_PIPELINER TARGET_ENABLE_BC_RESOLVER
%token <std::string> MAP REMAP
%token DLBRAKT
%token ACQ REL ACQ_REL SEQ_CST
// explicit vector operations
%token <std::string> VEC INDEX IOTA LEAPTR
// MMA related builtin operations
%token <std::string> MMA FILL LOAD STORE ROW COLUMN SCALE MASK
%token <std::string> UNROLL
%token <std::string> ACOS ASIN ATAN ATAN2 CEIL COS COSH EXP EXP2F EXPM1 FABS FMAF FRCP_RN FLOOR GELU ISFINITE FMAX FMIN ROUND RSQRT SIGMOID SINH SOFTPLUS SQRT TAN LOG1P LOG POW SIGN SIN TANH ALIGNUP ALIGNDOWN BIF_MMA TOCAST MAX_PARALLEL_BY
%token <std::string> ATOMIC_ADD ATOMIC_SUB ATOMIC_EXCH ATOMIC_MIN ATOMIC_MAX ATOMIC_AND ATOMIC_OR ATOMIC_XOR ATOMIC_CAS
%token <std::string> BAR_ARRIVE BAR_SYNC
%token <std::string> LIB_CALL
%token <std::string> FRAG
%token <std::string> APPLY REDUCE_MAX_STMT REDUCE_SUM_STMT ALL_REDUCE_SUM_STMT COPY_STMT
%token <std::string> REDUCE_MIN_STMT REDUCE_PROD_STMT
%token <std::string> ASM ASM_VOLATILE ASM_GOTO
%token <std::string> INTRINSIC_PREFIX
%token <std::string> INTRINSIC_NAMESPACE
%token <std::string> INTRINSIC_IDENTIFIER
// control related
%token <std::string> INTHDS IF ELSE PARA BY WITH IN FOREACH RET WHERE WHILE BREAK CONTINUE YIELD COOPERATIVE
%token <std::string> VECTORIZE

// non-terminals
%nterm <std::string> builtin_print_func arith_operation spanid cstrings arith_builtin_func atomic_builtin_func align_func id_with_namespace intrinsic_id
%nterm <ptr<DMAConfig>> dma_config
%nterm <Choreo::SwizMode> swiz_mode swiz_value
%nterm <int> promote_value
%nterm <std::string> dma_operation
%nterm <AST::DMAAttribute> dma_attrib
%nterm <bool> bool_value sync_type pass_by_ref tdma
%nterm <int> integer_value index_or_none const_sizeof
%nterm <Choreo::BaseType> fundamental_type
%nterm <AST::ptr<AST::CppSourceCode>> host_code inlcpp_stmt

%nterm <AST::ptr<AST::DeviceFunctionDecl>> device_function_decl
%nterm <std::string> device_attr device_attr_lists
%nterm <std::vector<AST::ptr<Choreo::DeviceDataType>>> device_params
%nterm <AST::ptr<Choreo::DeviceDataType>> device_type device_base_type device_complex_type device_param device_nested_type_list device_nested_type
%nterm <AST::ptr<AST::Memory>> storage_qual
%nterm <AST::ptr<AST::IntLiteral>> num_expr
%nterm <AST::ptr<AST::Call>> call_stmt
%nterm <PBAttributes> pb_attribute
%nterm <AST::DMAAsync> tdma_async
%nterm <AST::ptr<AST::Node>> any_code device_code foreach_block apply_block simple_val signed_simple_val template_val int_or_id device_passable declaration statement assignment dma_stmt buffer_map_stmt mma_stmt frag_stmt vec_load_assignment vec_store_stmt vec_cursor_stride_stmt wait_stmt trigger_stmt swap_stmt break_stmt continue_stmt yield_stmt asm_stmt intrinsic_decl range_expr param_mdspan_val param_stride_val chunkat_or_storage_or_select returnable span_init_val
%nterm <AST::ptr<AST::MultiNodes>> statements declarations assignments withins where_binds where_clause multi_decls named_spanned_decls named_fragment_decls spanned_decls named_scalar_decls scalar_decls named_event_decls event_decls stmts_block
%nterm <AST::ptr<AST::MultiValues>> value_list g_value_list template_value_list param_mdspan_list param_stride_list opt_param_stride_list range_exprs iv_list id_list with_matchers device_passables template_params ids_list subscriptions data_indices suffix_exprs optional_array_dims step_list opt_step_list opt_stride_list at_list opt_at_list opt_from_list
%nterm <std::pair<AST::ptr<AST::MultiValues>, AST::ptr<AST::MultiValues>>> shape_stride
%nterm <AST::ptr<AST::Expr>> reduce_dst_expr s_expr g_expr template_value_expr mdspan_expr mdspan_operator mdspan_val_expr ids_expr bound_expr subscript_like_expr dataid_expr call_expr vec_index_expr vec_load_expr vec_fill_expr legacy_vec_load_expr ituple_derivation internal_sizeof_expr sizeof_expr frag_expr mma_exec_operand_expr opt_stream_bind vector_width_expr
%nterm <std::vector<AST::ptr<AST::Expr>>> vec_leaptr_extra_strides
%nterm <std::string> vec_index_keyword
%nterm <AST::ptr<AST::AttributeExpr>> suffix_expr
%nterm <AST::ptr<AST::DataType>> scalar_type void_type auto_type param_type return_type mdspan_as_type
%nterm <AST::ptr<AST::DataAccess>> data_element
%nterm <AST::ptr<AST::ParamList>> parameter_list
%nterm <AST::ptr<AST::Parameter>> parameter
%nterm <AST::ptr<AST::ChoreoFunction>> dsl_function
%nterm <AST::ptr<AST::MultiDimSpans>> unnamed_mdspan_decl mdspan_list mdspan_derivation param_mdspan
%nterm <AST::ptr<AST::NamedTypeDecl>> named_mdspan_decl
%nterm <AST::ptr<AST::NamedVariableDecl>> named_ituple_decl spanned_decl scalar_decl event_decl
%nterm <AST::ptr<AST::IntTuple>> ituple_list
%nterm <AST::ptr<AST::WithBlock>> within_block
%nterm <AST::ptr<AST::InThreadsBlock>> inthreads_block
%nterm <AST::ptr<AST::WhileBlock>> while_block
%nterm <AST::ptr<AST::IfElseBlock>> if_else_block
%nterm <AST::ptr<AST::WithIn>> within
%nterm <AST::ptr<AST::WhereBind>> where_bind
%nterm <AST::ptr<AST::ParallelBy>> paraby_block parabys paraby
%nterm <AST::ptr<AST::Return>> return_stmt
%nterm <AST::ptr<AST::Synchronize>> sync_stmt
%nterm <AST::ptr<AST::Barrier>> barrier_stmt
%nterm <AST::ptr<AST::Fence>> fence_stmt
%nterm <Choreo::FenceOrder> fence_order_opt
%nterm <Choreo::ParallelLevel> fence_scope fence_scope_opt
%nterm <std::vector<ptr<AST::SpannedOperation>>> spanned_ops
%nterm <ptr<AST::SpannedOperation>> spanned_op
%nterm <AST::ptr<AST::ChunkAt>> chunkat_expr subdata_expr
%nterm <AST::ptr<AST::Select>> select_expr
%nterm <AST::MMAOperation::ExecMethod> mma_exec_method
%nterm <std::vector<int>> mma_issue_order mma_schedule_attribute
%nterm <Choreo::Storage> param_storage scoped_storage
%nterm <int64_t> alignment_spec
%nterm <PLAnnotation> note_pl

// resolving the ambiguity of dangling ELSE
%nonassoc IF_PREC
%nonassoc ELSE

// precedence (low to high) and associativity
%right ASSIGN
%right COL
%right QES
%left OR
%left AND
%left EQ NE
%left LE GE GT LT
%left LSHIFT RSHIFT
%left PLUS MINUS
%left STAR SLASH PECET
%left UBMINUS UBPLUS
%left UBSTAR UBSLASH UBPECET
%right NOT PPLUS MMINUS
%left AMP CARET PIPE
%left UBOUND
%left TILDE
%left DOT
%nonassoc LPAREN RPAREN
%nonassoc LBRAKT RBRAKT
%left FNSPAN

%nonassoc HOST_CODE_REDUCE
%left HOST_CODE_SHIFT
%left HOST_CODE

%type<bool> asm_volatile_opt
%type<std::vector<ptr<AST::AsmOperand>>> asm_op_list
%type<ptr<AST::AsmOperand>> asm_op
%type<std::vector<std::string>> asm_clobber_list

%%

program
    : %empty {}
  | program any_code { if ($2 != nullptr) root.stmts->Append($2); }
    ;

any_code
    : host_code %prec HOST_CODE_REDUCE { $$ = $1; }
    | dsl_function { $$ = $1; }
    | device_code { $$ = $1; }
    ;

device_code
    : DEVICE_CODE /* can not be empty */ {
        $$ = AST::Make<AST::CppSourceCode>(@1, $1, AST::CppSourceCode::Device);
      }
    | device_function_decl { $$ = $1; }
    ;

host_code
    : HOST_CODE /* can not be empty */ {
        $$ = AST::Make<AST::CppSourceCode>(@1, $1, AST::CppSourceCode::Host);
      }
    | host_code HOST_CODE %prec HOST_CODE_SHIFT {
        $1->code += $2;
        $$ = $1;
      }
    ;

device_base_type
    : BOOL { $$ = MakeDeviceDataType("bool",$1); }
    | S8 { $$ = MakeDeviceDataType("char", $1); }
    | S16 { $$ = MakeDeviceDataType("short", $1); }
    | INT { $$ = MakeDeviceDataType("int", $1); }
    | S64 { $$ = MakeDeviceDataType("long long", $1); }
    | U8 { $$ = MakeDeviceDataType("unsigned char", BaseType::U8); }
    | U16 { $$ = MakeDeviceDataType("unsigned short", BaseType::U16); }
    | U32 { $$ = MakeDeviceDataType("unsigned int", BaseType::U32); }
    | U64 { $$ = MakeDeviceDataType("unsigned long long", BaseType::U64); }
    | SIGNED S8 { $$ = MakeDeviceDataType($1 + " char", BaseType::S8); }
    | SIGNED S16 { $$ = MakeDeviceDataType($1 + " short", BaseType::S16); }
    | SIGNED INT { $$ = MakeDeviceDataType($1 + " int", BaseType::S32); }
    | SIGNED S64 { $$ = MakeDeviceDataType($1 + " long long", BaseType::S64); }
    | UNSIGNED S8 { $$ = MakeDeviceDataType($1 + " char", BaseType::U8); }
    | UNSIGNED S16 { $$ = MakeDeviceDataType($1 + " short", BaseType::U16); }
    | UNSIGNED INT { $$ = MakeDeviceDataType($1 + " int", BaseType::U32); }
    | UNSIGNED S64 { $$ = MakeDeviceDataType($1 + " long long", BaseType::U64); }
    | F32 { $$ = MakeDeviceDataType("float", $1); }
    | F64 { $$ = MakeDeviceDataType("double", $1); }
    | VOID { $$ = MakeDeviceDataType("void", $1); }
    | IDENTIFIER { $$ = MakeDeviceDataType($1, BaseType::UNKNOWN); }
    | SIGNED IDENTIFIER { $$ = MakeDeviceDataType($1, BaseType::UNKNOWN); }
    | UNSIGNED IDENTIFIER { $$ = MakeDeviceDataType($1, BaseType::UNKNOWN); }
    ;

device_nested_type
    : IDENTIFIER LT device_nested_type_list GT {
        auto type_str = $1 + "<" + $3->GetTypeStr() + ">";
        $3->SetTypeStr(type_str);
        $3->SetPlainName(type_str);
        $3->SetDataType(BaseType::UNKNOWN);
        $$ = $3;
      }
    | device_base_type {
        $$ = $1;
      }
    ;

device_nested_type_list
    : %empty { $$ = MakeDeviceDataType("", BaseType::UNKNOWN); }
    | device_nested_type_list COMMA device_complex_type {
        auto type_str = $1->GetTypeStr() + ", " + $3->GetTypeStr();
        $1->SetTypeStr(type_str);
        $1->SetDataType(BaseType::UNKNOWN);
        $$ = $1;
      }
    | device_type { $$ = $1; }
    ;

device_complex_type
    :  device_complex_type DCOLS device_nested_type  {
        auto type_str = $1->GetTypeStr() + "::" + $3->GetTypeStr();
        auto plain_name = $1->PlainName() + "::" + $3->PlainName();
        $1->SetTypeStr(type_str);
        $1->SetPlainName(plain_name);
        $1->SetDataType(BaseType::UNKNOWN);
        $$ = $1;
      }
    | device_nested_type {
      $$ = $1;
    }
    ;

device_type
    : device_complex_type { $$ = $1; }
    | device_type STAR {
        auto type_str = $1->GetTypeStr() + " *";
        $1->SetTypeStr(type_str);
        if (!$1->IsNaiveType() || $1->IsPointerType()) {
          $1->SetDataType(BaseType::UNKNOWN);
        }
        $1->pointer_count++;
        $1->SetPointerType(true);
        $$ = $1;
      }
    | device_type AMP {
        auto type_str = $1->GetTypeStr() + " &";
        $1->SetTypeStr(type_str);
        $$ = $1;
      }
    | device_type AND {
        auto type_str = $1->GetTypeStr() + " &&";
        $1->SetTypeStr(type_str);
        $$ = $1;
      }
    | device_type CONST STAR {
        auto type_str =$1->GetTypeStr() + " const *";
        $1->SetTypeStr(type_str);
        if (!$1->IsNaiveType() || $1->IsPointerType()) {
          $1->SetDataType(BaseType::UNKNOWN);
        }
        $1->SetPointerType(true);
        $$ = $1;
      }
    | CONST device_complex_type {
        auto type_str = $2->GetTypeStr() + " " + $1;
        $2->SetTypeStr(type_str);
        $$ = $2;
      }
    | TYPENAME device_complex_type {
        auto type_str = $2->GetTypeStr() + " " + $1;
        $2->SetTypeStr(type_str);
        $$ = $2;
      }
    ;

device_params
    : %empty { $$ = std::vector<AST::ptr<Choreo::DeviceDataType>>(); }
    | device_param { $$ = std::vector<AST::ptr<Choreo::DeviceDataType>>({$1}); }
    | device_params COMMA device_param { $1.push_back($3); $$ = $1; }
    ;

device_param
    : device_type { $$ = $1; }
    | device_type IDENTIFIER { $$ = $1; }
    | device_type IDENTIFIER ASSIGN DEVICE_EXPR { $$ = $1; $$->init_expr = $4; }
    | device_attr device_param { $$ = $2; $$->attr = $1; }
    ;

device_attr_lists
    : LPAREN device_attr_lists RPAREN {
        $$ = "(" + $2 + ")";
      }
    | IDENTIFIER COMMA device_attr_lists {
        $$ = $1 + ", " + $3;
      }
    | IDENTIFIER LPAREN device_attr_lists RPAREN {
        $$ = $1 + "(" + $3 + ")";
      }
    | IDENTIFIER {
        $$ = $1;
      }
    | VAL { $$ = $1; }
    ;

device_attr
    : ATTR_ID { $$ = $1; }
    | STATIC { $$ = $1; }
    | INLINE { $$ = $1; }
    | EXTERN { $$ = $1; }
    | EXTERN VAL { $$ = $1 + " " + $2; }
    | ATTRIBUTE device_attr_lists {
        $$ = $1 + $2;
      }
    ;

device_function_decl
    : device_type IDENTIFIER LPAREN device_params RPAREN {
        $$ = AST::Make<AST::DeviceFunctionDecl>(@2);
        $$->name = $2;
        $$->ret_type = $1;
        $$->param_types = $4;
      }
    | device_type device_attr IDENTIFIER LPAREN device_params RPAREN {
        $$ = AST::Make<AST::DeviceFunctionDecl>(@2);
        $$->name = $3;
        $$->ret_type = $1;
        $$->param_types = $5;
      }
    | device_attr device_function_decl {
        $$ = $2;
      }
    | DEVICE_TEMPLATE device_function_decl {
        $$ = $2;
        $$->templates = $1;
      }
    ;

// choreo function declaration
dsl_function
    : ATTR_CO return_type IDENTIFIER LPAREN parameter_list RPAREN LBRACE statements RBRACE {
        $$ = AST::Make<AST::ChoreoFunction>(@1);
        $$->name = $3;
        $$->f_decl.name = $3;
        $$->f_decl.ret_type = $2;
        $$->f_decl.params = $5;
        $$->stmts = $8;
        symtab.Reset();
      }
    ;

return_type
    : param_type { $$ = $1; }
    | void_type  { $$ = $1; }
    | auto_type  { $$ = $1; }
    ;

param_type
    : scalar_type { $$ = $1; }
    | STREAM { $$ = AST::Make<AST::DataType>(@1, BaseType::STREAM); }
    | fundamental_type param_mdspan {
        $$ = AST::Make<AST::DataType>(@1, $1, $2);
      }
    ;

param_mdspan
    : MDSPAN LT NUM GT {
        $$ = AST::Make<AST::MultiDimSpans>(@2, "", $3);
      }
    | LBRAKT param_mdspan_list opt_param_stride_list RBRAKT {
        $$ = AST::Make<AST::MultiDimSpans>(@2, "", $2);
        if ($3) $$->SetStrides($3);
      }
    | LBRAKT LBRAKT param_mdspan_list opt_param_stride_list RBRAKT RBRAKT  {
        $$ = AST::Make<AST::MultiDimSpans>(@3, "", $3);
        if ($4) $$->SetStrides($4);
      }
    | MDSPAN LBRAKT param_mdspan_list opt_param_stride_list RBRAKT {
        $$ = AST::Make<AST::MultiDimSpans>(@1, "", $3);
        if ($4) $$->SetStrides($4);
      }
    | MDSPAN LBRAKT LBRAKT param_mdspan_list opt_param_stride_list RBRAKT RBRAKT {
        $$ = AST::Make<AST::MultiDimSpans>(@1, "", $4);
        if ($5) $$->SetStrides($5);
      }
    ;

param_mdspan_list
    : param_mdspan_list COMMA param_mdspan_val {
        $1->Append($3);
        $$ = $1;
      }
    | param_mdspan_val {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    ;

param_mdspan_val
    : QES   { $$ = AST::Make<AST::IntLiteral>(@1); }
    | DQES   { $$ = AST::Make<AST::NoValue>(@1); }
    | num_expr { $$ = $1; }
    | IDENTIFIER {
        $$ = AST::Make<AST::Identifier>(@1, $1);
        if (!symtab.Exists($1)) // allows same dim name
          symtab.AddSymbol($1, MakeIntegerType());
      }
    ;

opt_param_stride_list
    : COL param_stride_list {
        $$ = $2;
      }
    | %empty { $$ = nullptr; }
    ;

param_stride_list
    : param_stride_list COMMA param_stride_val {
        $1->Append($3);
        $$ = $1;
      }
    | param_stride_val {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    ;

param_stride_val
    : num_expr { $$ = $1; }
    | MINUS NUM { $$ = AST::Make<AST::IntLiteral>(@1, -$2); }
    | PLUS NUM { $$ = AST::Make<AST::IntLiteral>(@1, $2); }
    | IDENTIFIER {
        $$ = AST::Make<AST::Identifier>(@1, $1);
        if (!symtab.Exists($1))
          symtab.AddSymbol($1, MakeIntegerType());
      }
    ;

num_expr
    : NUM   { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    /* related to promotion */
    | num_expr PLUS num_expr { $$ = AST::Make<AST::IntLiteral>(@1, $1->Val() + $3->Val()); }
    | num_expr MINUS num_expr { $$ = AST::Make<AST::IntLiteral>(@1, $1->Val() - $3->Val()); }
    | num_expr STAR num_expr { $$ = AST::Make<AST::IntLiteral>(@1, $1->Val() * $3->Val()); }
    | num_expr SLASH num_expr { $$ = AST::Make<AST::IntLiteral>(@1, $1->Val() / $3->Val()); }
    | num_expr PECET num_expr { $$ = AST::Make<AST::IntLiteral>(@1, $1->Val() % $3->Val()); }
    | LPAREN num_expr RPAREN { $$ = AST::Make<AST::IntLiteral>(@1, $2->Val()); }

void_type
    : VOID  { $$ = AST::Make<AST::DataType>(@1, $1); }
    ;

auto_type
    : AUTO  { $$ = AST::Make<AST::DataType>(@1, BaseType::UNKNOWN); }
    ;

scalar_type
    : fundamental_type { $$ = AST::Make<AST::DataType>(@1, $1, true);}
    | BOOL   { $$ = AST::Make<AST::DataType>(@1, $1, false); }
    | INT { $$ = AST::Make<AST::DataType>(@1, $1, false); }
    ;

mdspan_as_type
    : fundamental_type LBRAKT g_value_list RBRAKT {
        // if it contains a single mdspan, use it directly
        ptr<AST::MultiDimSpans> mds = nullptr;
        if ($3->Count() == 1)
          if (auto e = dyn_cast<AST::Expr>($3->ValueAt(0)))
            if (auto mdss = dyn_cast<AST::MultiDimSpans>(e->GetReference()))
              mds = mdss;

        if (!mds) mds = AST::Make<AST::MultiDimSpans>(@3, "", $3);
        $$ = AST::Make<AST::DataType>(@1, $1, mds);
      }
    | fundamental_type LBRAKT AUTO RBRAKT {
        $$ = AST::Make<AST::DataType>(@1, $1);
        $$->infer_span = true;
      }
    ;

fundamental_type
    : F64   { $$ = $1; }
    | TF32   { $$ = $1; }
    | F32   { $$ = $1; }
    | F16   { $$ = $1; }
    | BF16  { $$ = $1; }
    | F8_E4M3 { $$ = $1; }
    | F8_E5M2 { $$ = $1; }
    | F8_UE4M3 { $$ = $1; }
    | F8_UE8M0 { $$ = $1; }
    | F6_E2M3 { $$ = $1; }
    | F6_E3M2 { $$ = $1; }
    | F4_E2M1 { $$ = $1; }
    | U1 { $$ = $1; }
    | BIN1 { $$ = $1; }
    | S2 { $$ = $1; }
    | U2 { $$ = $1; }
    | S4 { $$ = $1; }
    | U4 { $$ = $1; }
    | S6 { $$ = $1; }
    | U6 { $$ = $1; }
    | U16   { $$ = $1; }
    | S16   { $$ = $1; }
    | U8    { $$ = $1; }
    | S8    { $$ = $1; }
    | U32   { $$ = $1; }
    | S32   { $$ = $1; }
    | U64   { $$ = $1; }
    | S64   { $$ = $1; }
    ;

simple_val
    : NUM { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    | U32_LITERAL { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    | S64_LITERAL { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    | U64_LITERAL { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    | bool_value { $$ = AST::Make<AST::BoolLiteral>(@1, $1); }
    | FPVAL  { $$ = AST::Make<AST::FloatLiteral>(@1, $1); }
    | DFPVAL { $$ = AST::Make<AST::FloatLiteral>(@1, $1); }
    | cstrings { $$ = AST::Make<AST::StringLiteral>(@1, $1); }
    | IDENTIFIER { $$ = AST::Make<AST::Identifier>(@1, $1); }
    | IDENTIFIER FNSPAN { $$ = AST::Make<AST::Identifier>(@1, $1 + $2); }
    ;

// DMA pad values are scalar leaves rather than general s_expr operands.
signed_simple_val
    : simple_val { $$ = $1; }
    | MINUS NUM { $$ = AST::Make<AST::IntLiteral>(@1, -$2); }
    | MINUS FPVAL { $$ = AST::Make<AST::FloatLiteral>(@1, -$2); }
    | MINUS DFPVAL { $$ = AST::Make<AST::FloatLiteral>(@1, -$2); }
    ;

int_or_id
    : integer_value { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    | IDENTIFIER {
        if (!symtab.Exists($1))
          Parser::error(@1,
            "The symbol `" + $1 + "' has not been defined.");
        $$ = AST::Make<AST::Identifier>(@1, $1);
      }
    ;

bool_value
    : TRUE { $$ = true; }
    | FALSE { $$ = false; }
    ;

parameter_list
    : %empty {
        $$ = AST::Make<AST::ParamList>(loc);
      }
    | parameter_list COMMA parameter {
        $1->values.push_back($3);
        $$ = $1;
      }
    | parameter {
        $$ = AST::Make<AST::ParamList>(@1);
        $$->values.push_back($1);
      }
    ;

scoped_storage
    : STORAGE { $$ = $1; }
    | STORAGE LT PBLEVEL GT {
        if ($1 == Storage::SHARED && $3 == ParallelLevel::GROUP)
          $$ = Storage::GROUP_SHARED;
        else {
          Parser::error(@3,
              "only 'shared<group>' is a valid scoped storage; use bare "
              "'local'/'shared'/'global' for other scopes.");
          $$ = $1;
        }
      }
    ;

param_storage
    : scoped_storage {
        if ($1 == Storage::SHARED)
          Parser::error(@1, "the shared data can not be used as a parameter.");
        else if ($1 == Storage::LOCAL)
          Parser::error(@1, "the local data can not be used as a parameter.");
        else if ($1 == Storage::GROUP_SHARED)
          Parser::error(@1,
              "the shared<group> data can not be used as a parameter.");
        else
          $$ = $1;
      }
    ;

parameter
    : param_type pass_by_ref IDENTIFIER { /* handle parameter type and name here */
        symtab.AddSymbol($3, $1->GetType());
        $$ = AST::Make<AST::Parameter>(@1, $1, AST::Make<AST::Identifier>(@3, $3), $2);
      }
    | param_type pass_by_ref {
        $$ = AST::Make<AST::Parameter>(@1, $1, AST::Make<AST::Identifier>(@1), $2);
      }
    | param_storage param_type pass_by_ref IDENTIFIER { /* handle parameter type and name here */
        symtab.AddSymbol($4, $2->GetType());
        $$ = AST::Make<AST::Parameter>(@1, $2, AST::Make<AST::Identifier>(@4, $4), $3, ParamAttr::GLOBAL_INPUT);

      }
    | param_storage param_type pass_by_ref {
        $$ = AST::Make<AST::Parameter>(@1, $2, AST::Make<AST::Identifier>(@2), $3, ParamAttr::GLOBAL_INPUT);
      }
    | param_storage param_type pass_by_ref IDENTIFIER QES {
        if ($1 != Storage::GLOBAL)
          Parser::error(@5,
              "optional marker '?' is only allowed on global parameters.");
        symtab.AddSymbol($4, $2->GetType());
        $$ = AST::Make<AST::Parameter>(@1, $2,
              AST::Make<AST::Identifier>(@4, $4), $3, ParamAttr::GLOBAL_INPUT,
              true);
      }
    | param_storage param_type pass_by_ref QES {
        Parser::error(@4, "optional parameters must be named.");
        $$ = AST::Make<AST::Parameter>(@1, $2,
              AST::Make<AST::Identifier>(@1), $3, ParamAttr::GLOBAL_INPUT,
              true);
      }
    | param_type pass_by_ref IDENTIFIER QES {
        Parser::error(@4,
            "optional marker '?' is only allowed on global parameters.");
        symtab.AddSymbol($3, $1->GetType());
        $$ = AST::Make<AST::Parameter>(@1, $1,
              AST::Make<AST::Identifier>(@3, $3), $2, ParamAttr::NONE, true);
      }
    | param_type pass_by_ref QES {
        Parser::error(@3,
            "optional marker '?' is only allowed on global parameters.");
        $$ = AST::Make<AST::Parameter>(@1, $1,
              AST::Make<AST::Identifier>(@1), $2, ParamAttr::NONE, true);
      }
    ;

pass_by_ref
    : %empty { $$ = false; }
    | AMP { $$ = true; }
    ;

statements
    : %empty { $$ = AST::Make<AST::MultiNodes>(loc); }
    | statements statement {
        if (auto mstmts = dyn_cast<AST::MultiNodes>($2)) {
          for (auto stmt : mstmts->AllSubs())
            $1->Append(stmt); // append multi-satements
        } else
          $1->Append($2);

        $$ = $1;
      }
    | statements SEMCOL { $$ = $1; }
    ;

statement
    : declarations SEMCOL        { $$ = $1; }
    | assignments  SEMCOL        { $$ = $1; }
    | dma_stmt     SEMCOL        { $$ = $1; }
    | buffer_map_stmt SEMCOL     { $$ = $1; }
    | mma_schedule_attribute mma_stmt SEMCOL {
        auto mma = cast<AST::MMA>($2);
        auto op = mma->GetOperation();
        if (op->Tag() != AST::MMAOperation::Exec) {
          error(@2, "[[schedule(k_tiles(...))]] only applies to an MMA execution statement");
          YYERROR;
        }
        op->SetIssueOrder(std::move($1));
        $$ = $2;
      }
    | mma_stmt     SEMCOL        { $$ = $1; }
    | frag_stmt    SEMCOL        { $$ = $1; }
    | vec_load_assignment SEMCOL { $$ = $1; }
    | vec_store_stmt SEMCOL      { $$ = $1; }
    | vec_cursor_stride_stmt SEMCOL { $$ = $1; }
    | wait_stmt    SEMCOL        { $$ = $1; }
    | trigger_stmt SEMCOL        { $$ = $1; }
    | call_stmt    SEMCOL        { $$ = $1; }
    | swap_stmt    SEMCOL        { $$ = $1; }
    | return_stmt  SEMCOL        { $$ = $1; }
    | sync_stmt    SEMCOL        { $$ = $1; }
    | barrier_stmt SEMCOL   { $$ = $1; }
    | fence_stmt SEMCOL     { $$ = $1; }
    | inlcpp_stmt  SEMCOL        { $$ = $1; }
    | break_stmt   SEMCOL        { $$ = $1; }
    | continue_stmt  SEMCOL      { $$ = $1; }
    | yield_stmt     SEMCOL      { $$ = $1; }
    | intrinsic_decl SEMCOL      { $$ = $1; }
    | paraby_block               { $$ = $1; }
    | within_block               { $$ = $1; }
    | inthreads_block            { $$ = $1; }
    | while_block                { $$ = $1; }
    | if_else_block              { $$ = $1; }
    | foreach_block              { $$ = $1; }
    | apply_block               { $$ = $1; }
    | asm_stmt     SEMCOL        { $$ = $1; }
    ;

intrinsic_decl
    : INTRINSIC_PREFIX LPAREN STRING RPAREN {
        CCtx().AddIntrinsicPrefix($3);
        $$ = AST::Make<AST::CompilerDirective>(
            @1, AST::CompilerDirective::IntrinsicPrefix, $3);
      }
    | INTRINSIC_NAMESPACE LPAREN STRING RPAREN {
        CCtx().AddIntrinsicNamespace($3);
        $$ = AST::Make<AST::CompilerDirective>(
            @1, AST::CompilerDirective::IntrinsicNamespace, $3);
      }
    ;

sync_stmt
    : SYNC DOT STORAGE {
        $$ = AST::Make<AST::Synchronize>(@1, $3);
      }
    ;

barrier_stmt
    : SYNC DOT BARRIER COL PBLEVEL {
        $$ = AST::Make<AST::Barrier>(@1, $5);
      }
    ;

fence_stmt
    : SYNC DOT FENCE fence_order_opt LT STORAGE GT fence_scope_opt {
        auto level = ($8 == ParallelLevel::NONE) ? DefaultLevelForStorage($6)
                                                 : $8;
        $$ = AST::Make<AST::Fence>(@1, level, $6, $4);
      }
    | SYNC DOT FENCE fence_order_opt fence_scope {
        $$ = AST::Make<AST::Fence>(@1, $5, Storage::NONE, $4);
      }
    ;

fence_order_opt
    : ACQ     { $$ = FenceOrder::ACQUIRE; }
    | REL     { $$ = FenceOrder::RELEASE; }
    | ACQ_REL { $$ = FenceOrder::ACQ_REL; }
    | SEQ_CST { $$ = FenceOrder::SEQ_CST; }
    | %empty  { $$ = FenceOrder::DEFAULT; }
    ;

fence_scope
    : COL PBLEVEL { $$ = $2; }
    ;

fence_scope_opt
    : fence_scope { $$ = $1; }
    | %empty      { $$ = ParallelLevel::NONE; }
    ;

return_stmt
    : RET            { $$ = AST::Make<AST::Return>(@1); }
    | RET returnable { $$ = AST::Make<AST::Return>(@1, $2); }
    ;

stmts_block
    : LBRACE statements RBRACE { $$ = $2; }
    | statement {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    | SEMCOL { $$ = AST::Make<AST::MultiNodes>(@1); }
    ;

opt_stream_bind
    : LT IDENTIFIER GT {
        $$ = AST::Make<AST::Expr>(@2,
               AST::Make<AST::Identifier>(@2, $2));
      }
    | %empty { $$ = nullptr; }
    ;

pb_attribute
    : DLBRAKT LAUNCHBOUNDS LPAREN g_value_list RPAREN RBRAKT RBRAKT {
        $$ = PBAttributes{};
        $$.launch_bounds = $4;
      }
    | DLBRAKT MAXNREG LPAREN s_expr RPAREN RBRAKT RBRAKT {
        $$ = PBAttributes{};
        $$.maxnreg = $4;
      }
    | DLBRAKT TARGET_NO_MEM_ALIAS_IN_VLDST_TAR RBRAKT RBRAKT {
        $$ = PBAttributes{};
        $$.target_function_attributes.push_back(
            "g" "cu::no_mem_alias_in_vldst_tar");
      }
    | DLBRAKT TARGET_LOOP_ITERATOR_LESS_THAN_1024 RBRAKT RBRAKT {
        $$ = PBAttributes{};
        $$.target_function_attributes.push_back(
            "g" "cu::loop_iterator_less_than_1024");
      }
    | DLBRAKT TARGET_ENABLE_SOFTWARE_PIPELINER RBRAKT RBRAKT {
        $$ = PBAttributes{};
        $$.target_function_attributes.push_back(
            "g" "cu::enable_software_pipeliner");
      }
    | DLBRAKT TARGET_ENABLE_BC_RESOLVER RBRAKT RBRAKT {
        $$ = PBAttributes{};
        $$.target_function_attributes.push_back("g" "cu::enable_bc_resolver");
      }
    | pb_attribute DLBRAKT LAUNCHBOUNDS LPAREN g_value_list RPAREN RBRAKT RBRAKT {
        $$ = $1;
        $$.launch_bounds = $5;
      }
    | pb_attribute DLBRAKT MAXNREG LPAREN s_expr RPAREN RBRAKT RBRAKT {
        $$ = $1;
        $$.maxnreg = $5;
      }
    | pb_attribute DLBRAKT TARGET_NO_MEM_ALIAS_IN_VLDST_TAR RBRAKT RBRAKT {
        $$ = $1;
        $$.target_function_attributes.push_back(
            "g" "cu::no_mem_alias_in_vldst_tar");
      }
    | pb_attribute DLBRAKT TARGET_LOOP_ITERATOR_LESS_THAN_1024 RBRAKT RBRAKT {
        $$ = $1;
        $$.target_function_attributes.push_back(
            "g" "cu::loop_iterator_less_than_1024");
      }
    | pb_attribute DLBRAKT TARGET_ENABLE_SOFTWARE_PIPELINER RBRAKT RBRAKT {
        $$ = $1;
        $$.target_function_attributes.push_back(
            "g" "cu::enable_software_pipeliner");
      }
    | pb_attribute DLBRAKT TARGET_ENABLE_BC_RESOLVER RBRAKT RBRAKT {
        $$ = $1;
        $$.target_function_attributes.push_back("g" "cu::enable_bc_resolver");
      }
    ;

paraby_block
    : pb_attribute PARA sync_type opt_stream_bind {
        paraby_symbols.clear();
      } parabys stmts_block {
        $6->SetAsync($3);
        if ($4) $6->SetStream($4);
        // attach statement to the inner-most pb
        auto pb = $6;
        while (!pb->stmts->None() && isa<AST::ParallelBy>(pb->stmts->SubAt(0)))
          pb = cast<AST::ParallelBy>(pb->stmts->SubAt(0));
        assert(pb->stmts->None() && "expect no statement.");
        pb->stmts = $7;
        if ($1.launch_bounds) $6->SetLaunchBoundsArgs($1.launch_bounds);
        if ($1.maxnreg) $6->SetMaxnregArg($1.maxnreg);
        for (const auto& attribute : $1.target_function_attributes)
          $6->AddTargetFunctionAttribute(attribute);
        $$ = $6;
      }
    | PARA sync_type opt_stream_bind {
        paraby_symbols.clear();
      } parabys stmts_block {
        $5->SetAsync($2);
        if ($3) $5->SetStream($3);
        // attach statement to the inner-most pb
        auto pb = $5;
        while (!pb->stmts->None() && isa<AST::ParallelBy>(pb->stmts->SubAt(0)))
          pb = cast<AST::ParallelBy>(pb->stmts->SubAt(0));
        assert(pb->stmts->None() && "expect no statement.");
        pb->stmts = $6;
        $$ = $5;
      }
    ;

parabys
    : parabys COMMA paraby note_pl {
        $3->SetLevel($4.level);
        if (!$4.device_target.empty())
          $3->SetDeviceTargetName($4.device_target);
        $3->SetCooperative($4.cooperative);
        auto pb = $1;
        while (!pb->stmts->None() && isa<AST::ParallelBy>(pb->stmts->SubAt(0)))
          pb = cast<AST::ParallelBy>(pb->stmts->SubAt(0));
        pb->stmts->Append($3);
        $$ = $1;
      }
    | paraby note_pl {
        $1->SetLevel($2.level);
        if (!$2.device_target.empty())
          $1->SetDeviceTargetName($2.device_target);
        $1->SetCooperative($2.cooperative);
        $$ = $1;
      }
    ; /* do not allow empty paraby */

paraby
    : BY s_expr {
        auto anon_id = AST::Make<AST::Identifier>(@1, SymbolTable::GetAnonName());
        $$ = AST::Make<AST::ParallelBy>(@1, anon_id, $2);
        $$->SetEnforced();
      }
    | IDENTIFIER BY s_expr {
        if (paraby_symbols.find($1) != paraby_symbols.end()) {
          Parser::error(@1, "The parallel variable '" + $1 + "' has been used in the same parallelby block.");
          YYERROR;
        }
        paraby_symbols.insert($1);
        symtab.AddSymbol($1, MakeUnknownType());
        // tolerate 'parallel p by [2]'
        if ($3->IsReference()) {
          if (auto mds = dyn_cast<AST::MultiDimSpans>($3->GetReference())) {
            if (auto mv = dyn_cast<AST::MultiValues>(mds->list)) {
              if (mv->Count() > 1) {
                Parser::error(@1, "The parallel variable '" + $1 + "' can not be assigned multiple bounds.");
                YYERROR;
              } else
                $$ = AST::Make<AST::ParallelBy>(@1, AST::Make<AST::Identifier>(@1, $1), cast<AST::Expr>(mv->ValueAt(0)));
            } else {
              auto expr = dyn_cast<AST::Expr>(mds->list);
              assert(expr);
              $$ = AST::Make<AST::ParallelBy>(@1, AST::Make<AST::Identifier>(@1, $1), expr);
            }
          } else
            $$ = AST::Make<AST::ParallelBy>(@1, AST::Make<AST::Identifier>(@1, $1), $3);
        } else
          $$ = AST::Make<AST::ParallelBy>(@1, AST::Make<AST::Identifier>(@1, $1), $3);
        $$->SetEnforced();
      }
    | IDENTIFIER ASSIGN LBRACE id_list RBRACE BY LBRAKT value_list RBRAKT {
        if (paraby_symbols.find($1) != paraby_symbols.end()) {
          Parser::error(@1, "The parallel variable '" + $1 + "' has been used in the same parallelby block.");
          //YYERROR;
        }
        paraby_symbols.insert($1);
        symtab.AddSymbol($1, MakeUnknownType());
        for (auto id : $4->AllValues()) {
          auto name = cast<AST::Identifier>(id)->name;
          if (paraby_symbols.find(name) != paraby_symbols.end()) {
            Parser::error(@1, "The parallel variable '" + name + "' has been used in the same parallelby block.");
            //YYERROR;
          }
          paraby_symbols.insert(name);
          symtab.AddSymbol(name, MakeUnknownType());
        }
        $8->SetDelimiter(", ");
        $$ = AST::Make<AST::ParallelBy>(@1, AST::Make<AST::Identifier>(@1, $1), nullptr, $4, $8);
        $$->SetBracketed(true);
        $$->SetEnforced();
      }
    | LBRACE id_list RBRACE BY LBRAKT value_list RBRAKT {
        for (auto id : $2->AllValues()) {
          auto name = cast<AST::Identifier>(id)->name;
          if (paraby_symbols.find(name) != paraby_symbols.end()) {
            Parser::error(@1, "The parallel variable '" + name + "' has been used in the same parallelby block.");
            //YYERROR;
          }
          paraby_symbols.insert(name);
          symtab.AddSymbol(name, MakeUnknownType());
        }
        auto anon_id = AST::Make<AST::Identifier>(@1, SymbolTable::GetAnonName());
        $6->SetDelimiter(", ");
        $$ = AST::Make<AST::ParallelBy>(@1, anon_id, nullptr, $2, $6);
        $$->SetBracketed(true);
        $$->SetEnforced();
      }
    ;

assignments
    : assignments COMMA assignment {
        $1->Append($3);
        $$ = $1;
      }
    | assignment {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    ;

declarations
    : declaration {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    | multi_decls { $$ = $1; }
    ;

declaration
    : named_mdspan_decl   { $$ = $1; }
    | named_ituple_decl   { $$ = $1; }
    ;

multi_decls
    : named_spanned_decls { $$ = $1; }
    | alignment_spec named_spanned_decls {
        for (auto item : $2->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(item);
          auto storage = decl->GetMemory()->Get();
          if (storage != Storage::LOCAL && storage != Storage::SHARED) {
            error(@1, "alignas is supported only for local or shared buffers");
            YYERROR;
          }
          decl->AddNote("alignment", std::to_string($1));
          if (auto aty = dyn_cast<SpannedArrayType>(decl->GetType()))
            aty->SetSlotAlignment(static_cast<size_t>($1));
          if (decl->type) {
            if (auto aty = dyn_cast<SpannedArrayType>(decl->type->GetType()))
              aty->SetSlotAlignment(static_cast<size_t>($1));
          }
        }
        $2->SetLOC(@1);
        $$ = $2;
      }
    | named_fragment_decls { $$ = $1; }
    | named_scalar_decls  { $$ = $1; }
    | named_event_decls   { $$ = $1; }
    ;

alignment_spec
    : ALIGNAS LPAREN num_expr RPAREN {
        int64_t alignment = static_cast<int64_t>($3->Val());
        if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
          error(@3, "alignas argument must be a positive power of two");
          YYERROR;
        }
        $$ = alignment;
      }
    ;

named_scalar_decls
    : MUTABLE scalar_type scalar_decls {
        assert($2->IsScalar() && "Not a scalar type.");
        $2->SetMutable(true);
        $2->ReGenSemaType();
        for (auto sub : $3->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(sub);
          decl->type = cast<AST::DataType>($2->Clone());
          decl->SetMutable(true);
          symtab.AddSymbol(decl->name_str, $2->GetType()->Clone());
          // override the data type
        }
        $$ = $3;
      }
    | scalar_type scalar_decls {
        assert($1->IsScalar() && "Not a scalar type.");
        for (auto sub : $2->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(sub);
          decl->type = cast<AST::DataType>($1->Clone());
          decl->SetMutable($1->IsMutable());
          symtab.AddSymbol(decl->name_str, $1->GetType()->Clone());
          // override the data type
        }
        $$ = $2;
      }
    | MUTABLE scalar_decls {
        // must apply type inference
        for (auto sub : $2->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(sub);
          decl->SetMutable(true);
          symtab.AddSymbol(decl->name_str, MakeUnknownType());
          // update the mutable specifier for scalar types
          decl->type->SetMutable(true);
        }
        $$ = $2;
      }
    | scoped_storage named_scalar_decls {
        for (auto sub : $2->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(sub);
          decl->SetMemory(AST::Make<AST::Memory>(@1, $1));
        }
        $$ = $2;
    }
    ;

scalar_decls
    : scalar_decls COMMA scalar_decl {
        $1->Append($3);
        $$ = $1;
      }
    | scalar_decl {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    ;

scalar_decl
    : IDENTIFIER ASSIGN s_expr {
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
             AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, $3);
      }
    | IDENTIFIER ASSIGN call_stmt {
        $3->SetExpr();
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
             AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, $3);
      }
    | IDENTIFIER ASSIGN LBRAKT {
        Parser::error(@3, "must use '{' and '}' to define an ituple.");
        YYERROR;
      }
    | IDENTIFIER {
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
            AST::Make<AST::DataType>(@1, BaseType::UNKNOWN));
      }
    | IDENTIFIER LBRACE s_expr RBRACE {
      $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
            AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, $3);
      }
    ;

named_event_decls
    : storage_qual EVENT event_decls {
        for (auto sub : $3->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(sub);
          auto sym_name = decl->name_str;
          symtab.AddSymbol(sym_name, MakeEventType($1->Get()));
          decl->mem = cast<AST::Memory>(cast<AST::Memory>($1->Clone()));
        }
        $$ = $3;
      }
    | storage_qual EVENT LT num_expr GT event_decls {
        int64_t tc = static_cast<int64_t>($4->Val());
        for (auto sub : $6->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(sub);
          auto sym_name = decl->name_str;
          symtab.AddSymbol(sym_name, MakeEventType($1->Get(), tc));
          decl->mem = cast<AST::Memory>(cast<AST::Memory>($1->Clone()));
          if (auto dt = dyn_cast<AST::DataType>(decl->type)) {
            dt->event_thread_count = tc;
            dt->ReGenSemaType();
          }
        }
        $$ = $6;
      }
    ;

event_decls
    : event_decls COMMA event_decl {
        $1->Append($3);
        $$ = $1;
      }
    | event_decl {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    ;

event_decl
    : IDENTIFIER optional_array_dims {
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
             AST::Make<AST::DataType>(@1, BaseType::EVENT, $2), nullptr);
        $$->SetArrayDims($2);
      }
    | IDENTIFIER optional_array_dims ASSIGN IDENTIFIER {
        if ($4 != "ready") {
          error(@4, "event initializer must be 'ready'");
          YYERROR;
        }
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
             AST::Make<AST::DataType>(@1, BaseType::EVENT, $2), nullptr);
        $$->SetArrayDims($2);
        $$->AddNote("event_ready");
      }
    ;

named_fragment_decls
    : FRAG mdspan_as_type spanned_decls {
        auto mem = AST::Make<AST::Memory>(loc, Storage::REG);
        for (auto item : $3->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(item);
          symtab.AddSymbol(decl->name_str, $2->GetType()->Clone());
          decl->type = cast<AST::DataType>($2->Clone());
          if (decl->IsArray()) {
            decl->type->array_dims = GenUninitValueList(decl->ArrayDimensions()->Count());
            decl->type->ReGenSemaType();
          }
          decl->mem = cast<AST::Memory>(mem->Clone());
          decl->AddNote("fragment_decl");
        }
        $3->SetLOC(@1);
        $$ = $3;
      }
    ;

named_spanned_decls
    : scoped_storage mdspan_as_type spanned_decls {
        auto mem = AST::Make<AST::Memory>(@1, $1);
        for (auto item : $3->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(item);
          symtab.AddSymbol(decl->name_str, $2->GetType()->Clone());
          decl->type = cast<AST::DataType>($2->Clone());
          if (decl->IsArray()) {
            // uninit array_dims in type
            decl->type->array_dims = GenUninitValueList(decl->ArrayDimensions()->Count());
            decl->type->ReGenSemaType();
          }
          decl->mem = cast<AST::Memory>(mem->Clone());
        }
        $3->SetLOC(@1);
        $$ = $3;
      }
    | mdspan_as_type spanned_decls {
        auto mem = AST::Make<AST::Memory>(loc);
        for (auto item : $2->AllSubs()) {
          auto decl = cast<AST::NamedVariableDecl>(item);
          symtab.AddSymbol(decl->name_str, $1->GetType()->Clone());
          decl->type = cast<AST::DataType>($1->Clone());
          if (decl->IsArray()) {
            // uninit array_dims in type
            decl->type->array_dims = GenUninitValueList(decl->ArrayDimensions()->Count());
            decl->type->ReGenSemaType();
          }
          decl->mem = cast<AST::Memory>(mem->Clone());
        }
        $2->SetLOC(@1);
        $$ = $2;
      }
    ;

spanned_decls
    : spanned_decl {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    | spanned_decls COMMA spanned_decl {
        $1->Append($3);
        $$ = $1;
      }
    ;

spanned_decl
    : IDENTIFIER optional_array_dims {
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1);
        $$->SetArrayDims($2);
      }
    | IDENTIFIER optional_array_dims span_init_val {
        $$ = AST::Make<AST::NamedVariableDecl>(@1, $1, nullptr, nullptr, nullptr, $3);
        $$->SetArrayDims($2);
      }
    ;

optional_array_dims
    : %empty {}
    | optional_array_dims LBRAKT s_expr RBRAKT {
        if ($1 == nullptr) {
          $1 = AST::Make<AST::MultiValues>(loc);
          $1->AddNote("array_dims");
        }
        $1->Append($3);
        $$ = $1;
      }
    ;

subscriptions
    : LBRAKT s_expr RBRAKT {
        // TODO: like `optional_array_dims`, consider adding note to do unified check?
        $$ = AST::Make<AST::MultiValues>(loc);
        $$->Append($2);
      }
    | subscriptions LBRAKT s_expr RBRAKT {
        $1->Append($3);
        $$ = $1;
      }
    ;

span_init_val
    : LBRACE s_expr RBRACE {
        $$ = $2;
      }
    ;

g_expr /* any expression like 'a[...]' are interpreted as derivation */
    : { parsing_derivation_decl = true; } s_expr {
        $$ = $2;
        parsing_derivation_decl = false;
      }
    ;

value_list /* contains at least one value */
    : value_list COMMA s_expr {
        $1->Append($3);
        $$ = $1;
      }
    | s_expr {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    ;

g_value_list /* contains at least two value */
    : g_value_list COMMA g_expr {
        $1->Append($3);
        $$ = $1;
      }
    | g_expr {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    ;

template_val
    : NUM { $$ = AST::Make<AST::IntLiteral>(@1, $1); }
    | MINUS NUM { $$ = AST::Make<AST::IntLiteral>(@1, -$2); }
    | id_with_namespace { $$ = AST::Make<AST::Identifier>(@1, $1); }
    | id_with_namespace FNSPAN { $$ = AST::Make<AST::Identifier>(@1, $1 + $2); }
    | scalar_type { $$ = $1; }
    ;

template_value_expr
    : template_val      { $$ = AST::Make<AST::Expr>(@1, $1); }
    | UBOUND IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, "ubound", AST::Make<AST::Identifier>(@2, $2));
      }
    | template_value_expr PLUS template_value_expr { $$ = AST::Make<AST::Expr>(@1, "+", $1, $3); }
    | template_value_expr MINUS template_value_expr { $$ = AST::Make<AST::Expr>(@1, "-", $1, $3); }
    | template_value_expr STAR template_value_expr { $$ = AST::Make<AST::Expr>(@1, "*", $1, $3); }
    | template_value_expr SLASH template_value_expr { $$ = AST::Make<AST::Expr>(@1, "/", $1, $3); }
    | template_value_expr PECET template_value_expr { $$ = AST::Make<AST::Expr>(@1, "%", $1, $3); }
    | CDIV LPAREN template_value_expr COMMA template_value_expr RPAREN { $$ = AST::Make<AST::Expr>(@1, "cdiv", $3, $5); }
    | template_value_expr UBOUND template_value_expr {$$ = AST::Make<AST::Expr>(@1, "#", $1, $3); }
    | template_value_expr LPAREN int_or_id RPAREN {
        $$ = AST::Make<AST::Expr>(@1, "dimof", $1, AST::Make<AST::IntIndex>(@3, $3));
      }
    ;

template_value_list
    : %empty {
        $$ = AST::Make<AST::MultiValues>(loc);
      }
    | template_value_list COMMA template_value_expr {
        $1->Append($3);
        $$ = $1;
      }
    | template_value_expr {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    ;

template_params
    : LT template_value_list GT {
        $$ = $2;
      }
    ;

spanid
    : IDENTIFIER FNSPAN { $$ = $1 + $2; }
    | IDENTIFIER { $$ = $1; }
    ;

mdspan_derivation
    : IDENTIFIER LBRAKT { parsing_derivation_decl = true; parsing_paren_as_index = true; } value_list RBRAKT {
        $$ = AST::Make<AST::MultiDimSpans>(@1, $1, $4);
        parsing_derivation_decl = false;
        parsing_paren_as_index = false;
      }
    | IDENTIFIER FNSPAN LBRAKT { parsing_derivation_decl = true; parsing_paren_as_index = true; } value_list RBRAKT {
        $$ = AST::Make<AST::MultiDimSpans>(@1, $1, $5);
        parsing_derivation_decl = false;
        parsing_paren_as_index = false;
      }
    ;

mdspan_list
    : LBRAKT { parsing_derivation_decl = true; } value_list RBRAKT {
        $$ = AST::Make<AST::MultiDimSpans>(@1, "", $3);
        parsing_derivation_decl = false;
      }
    ;

named_mdspan_decl
    : MDSPAN IDENTIFIER COL { parsing_derivation_decl = true; } s_expr {
        symtab.AddSymbol($2, MakeUninitMDSpanType());
        $$ = AST::Make<AST::NamedTypeDecl>(@2, $2, $5);
        parsing_derivation_decl = false;
      }
    | MDSPAN LT NUM GT IDENTIFIER COL { parsing_derivation_decl = true; } s_expr {
        symtab.AddSymbol($5, MakeRankedMDSpanType($3));
        $$ = AST::Make<AST::NamedTypeDecl>(@5, $5, $8, $3);
        parsing_derivation_decl = false;
      }
    | IDENTIFIER COL { parsing_derivation_decl = true; } s_expr {
        symtab.AddSymbol($1, MakeUninitMDSpanType());
        $$ = AST::Make<AST::NamedTypeDecl>(@1, $1, $4);
        parsing_derivation_decl = false;
      }
    | MDSPAN IDENTIFIER ASSIGN {
        Parser::error(@3, "must use ':' to initialize a mdspan.");
        YYERROR;
      }
    | MDSPAN LT NUM GT IDENTIFIER ASSIGN {
        Parser::error(@3, "must use ':' to initialize a mdspan.");
        YYERROR;
      }
    ;

ituple_list
    : LBRACE g_value_list RBRACE {
        $2->SetDelimiter(", ");
        $$ = AST::Make<AST::IntTuple>(@1, "", $2);
      }
    ;

named_ituple_decl
    : ITUPLE IDENTIFIER ASSIGN g_expr {
        symtab.AddSymbol($2, MakeUninitITupleType());
        $$ = AST::Make<AST::NamedVariableDecl>(@2,
              $2, AST::Make<AST::DataType>(@1, BaseType::ITUPLE), nullptr, $4);
      }
    | ITUPLE LT NUM GT IDENTIFIER ASSIGN g_expr {
        symtab.AddSymbol($5, MakeUninitITupleType());
        $$ = AST::Make<AST::NamedVariableDecl>(@5,
              $5, AST::Make<AST::DataType>(@1, BaseType::ITUPLE, $3), nullptr, $7);
      }
    | ITUPLE IDENTIFIER COL {
        Parser::error(@3, "must use '=' to initialize an ituple.");
        YYERROR;
      }
    | ITUPLE IDENTIFIER LBRAKT s_expr RBRAKT {
        Parser::error(@2, "no ituple array is allowed.");
        YYERROR;
      }
    | ITUPLE IDENTIFIER {
        Parser::error(@2, "an ituple must be initialized.");
        YYERROR;
      }
    ; // do not allow uninitialized ituple

/*
spanas_spanned_decl
    : IDENTIFIER ASSIGN { ignore_fndata = true; } ids_expr span_as {
        symtab.AddSymbol($1, MakeUnknownType());
        auto ide = ElementMultiValues($4);
        $5->id = ide.first;
        auto expr = AST::Make<AST::Expr>(@1, $5);
        $$ = AST::Make<AST::NamedVariableDecl>(@1,
              $1, AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, expr);
        // TODO: make it a named variable instead of expr assignment
        // $$ = AST::Make<AST::NamedVariableDecl>(@1, $1, nullptr, nullptr, $5, $4);
        ignore_fndata = false;
      }
    ;
*/

note_pl
    : COL PBLEVEL { $$ = PLAnnotation($2); }
    | COL PBLEVEL LPAREN IDENTIFIER RPAREN {
        if ($2 != ParallelLevel::DEVICE) {
          Parser::error(@2, "parameterized level annotation is only valid for 'device'.");
          YYERROR;
        }
        $$ = PLAnnotation($2, $4);
      }
    | COL PBLEVEL LT COOPERATIVE GT {
        $$ = PLAnnotation($2, "", true);
      }
    | COL PBLEVEL LPAREN IDENTIFIER RPAREN LT COOPERATIVE GT {
        if ($2 != ParallelLevel::DEVICE) {
          Parser::error(@2, "parameterized level annotation is only valid for 'device'.");
          YYERROR;
        }
        $$ = PLAnnotation($2, $4, true);
      }
    | %empty { $$ = PLAnnotation(); }
    ;

storage_qual
    : %empty { $$ = AST::Make<AST::Memory>(loc); }
    | scoped_storage { $$ = AST::Make<AST::Memory>(@1, $1); }
    ;

arith_operation
    : PLUS  { $$ = "+"; }
    | MINUS { $$ = "-"; }
    | STAR  { $$ = "*"; }
    | SLASH { $$ = "/"; }
    | PECET { $$ = "%"; }
    ;

assignment
    : IDENTIFIER ASSIGN s_expr {
        // Note: It checks the symbol existance without considering its scope.
        //       As a result, it generates NamedVariableDecls conservatively,
        //       where some symbol with a same name of outer scope ones is
        //       treated as Assignment. AST visitors must take care of this.
        if (!symtab.Exists($1)) {
          // since the symbol is not defined, it is a declaration without type annotation
          symtab.AddSymbol($1, MakeUnknownType());
          $$ = AST::Make<AST::NamedVariableDecl>(@1,
                $1, AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, $3);
          break;
        } else {
          $$ = AST::Make<AST::Assignment>(@2, $1, $3);
        }
      }
  /*
    | IDENTIFIER ASSIGN ids_expr span_as {
        symtab.AddSymbol($1, MakeUnknownType());
        auto ide = ElementMultiValues($3);
        $4->id = ide.first;
        auto expr = AST::Make<AST::Expr>(@1, $4);
        $$ = AST::Make<AST::NamedVariableDecl>(@1,
              $1, AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, expr);
        // TODO: make it a named variable instead of expr assignment
        // $$ = AST::Make<AST::NamedVariableDecl>(@1, $1, nullptr, nullptr, $5, $4);
      }
  */
    | IDENTIFIER ASSIGN ituple_derivation {
        $$ = AST::Make<AST::NamedVariableDecl>(@1,
              $1, AST::Make<AST::DataType>(@1, BaseType::ITUPLE), nullptr, $3);
      }
    | IDENTIFIER ASSIGN call_stmt {
        $3->SetExpr();
        $$ = AST::Make<AST::Assignment>(@1, $1, $3);
      }
    | IDENTIFIER arith_operation ASSIGN s_expr {
        if (!symtab.Exists($1)) {
          Parser::error(@1, "The symbol '" + $1 + "` has not been defined.");
        } else {
          auto da = AST::Make<AST::DataAccess>(@1, AST::Make<AST::Identifier>(@1, $1));
          auto da_expr = AST::Make<AST::Expr>(@1, da);
          da_expr->AddNote("update");
          $$ = AST::Make<AST::Assignment>(@3, da, AST::Make<AST::Expr>(@2, $2, da_expr, $4));
          $$->AddNote("update");
        }
      }
    | IDENTIFIER ASSIGN select_expr {
        if (!symtab.Exists($1)) {
          // since the symbol is not defined, it is a declaration without type annotation
          symtab.AddSymbol($1, MakeUnknownType());
          $$ = AST::Make<AST::NamedVariableDecl>(@1, $1,
                 AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, $3);
          break;
        } else {
          $$ = AST::Make<AST::Assignment>(@2, $1, $3);
        }
      }
    | data_element ASSIGN s_expr {
        $$ = AST::Make<AST::Assignment>(@1, $1, $3);
      }
    | data_element ASSIGN call_stmt {
        $3->SetExpr();
        $$ = AST::Make<AST::Assignment>(@1, $1, $3);
      }
    | subscript_like_expr ASSIGN s_expr {
        $$ = AST::Make<AST::Assignment>(@1, $1, $3);
      }
    | subscript_like_expr ASSIGN call_stmt {
        $3->SetExpr();
        $$ = AST::Make<AST::Assignment>(@1, $1, $3);
      }
    | data_element arith_operation ASSIGN s_expr {
        std::string dname = $1->GetDataName();
        if (SuffixedWith(dname, ".data")) dname = dname.substr(0, dname.size() - 5);
        if (!symtab.Exists(dname)) {
          Parser::error(@1, "The symbol '" + dname + "` has not been defined.");
        } else {
          $$ = AST::Make<AST::Assignment>(@3, cast<AST::DataAccess>($1->Clone()),
                AST::Make<AST::Expr>(@2, $2, AST::Make<AST::Expr>(@1, $1), $4));
        }
      }
    | IDENTIFIER ASSIGN subdata_expr {
        symtab.AddSymbol($1, MakeUnknownType());
        auto & sops = $3->AllOperations();
        if ((sops.size() == 1) && (isa<AST::SOP::Reshape>($3->FirstOp()))) {
          auto rop = dyn_cast<AST::SOP::Reshape>($3->FirstOp());
          auto ref_id = AST::Make<AST::Identifier>(@3, $3->RefSymbol());
          auto sa = AST::Make<AST::SpanAs>(@1, ref_id, rop->GetNewSpan());
          if ($3->indices && $3->indices->Count() > 0)
            sa->subscriptions = $3->indices;
          auto expr = AST::Make<AST::Expr>(@3, sa);
          $$ = AST::Make<AST::NamedVariableDecl>(@1,
                $1, AST::Make<AST::DataType>(@1, BaseType::UNKNOWN), nullptr, expr);
        } else {
          // TODO: make it a named variable instead of expr assignment
          // $$ = AST::Make<AST::NamedVariableDecl>(@1, $1, nullptr, nullptr, $5, $4);
          $$ = AST::Make<AST::Assignment>(@1, $1, AST::Make<AST::Expr>(@1, $3));
        }
      }
    | IDENTIFIER ASSIGN LBRAKT {
        Parser::error(@3, "must use '{' and '}' to define an ituple.");
        YYERROR;
      }
    ;

/* simple expression: no ambiguity with [] */
s_expr
    : s_expr PLUS s_expr { $$ = AST::Make<AST::Expr>(@1, "+", $1, $3); }
    | s_expr MINUS s_expr { $$ = AST::Make<AST::Expr>(@1, "-", $1, $3); }
    | s_expr STAR s_expr { $$ = AST::Make<AST::Expr>(@1, "*", $1, $3); }
    | s_expr SLASH s_expr { $$ = AST::Make<AST::Expr>(@1, "/", $1, $3); }
    | s_expr PECET s_expr { $$ = AST::Make<AST::Expr>(@1, "%", $1, $3); }
    | CDIV LPAREN s_expr COMMA s_expr RPAREN { $$ = AST::Make<AST::Expr>(@1, "cdiv", $3, $5); }
    | s_expr OR s_expr { $$ = AST::Make<AST::Expr>(@1, "||", $1, $3); }
    | s_expr PIPE s_expr { $$ = AST::Make<AST::Expr>(@1, "|", $1, $3); }
    | s_expr AMP s_expr { $$ = AST::Make<AST::Expr>(@1, "&", $1, $3); }
    | s_expr CARET s_expr { $$ = AST::Make<AST::Expr>(@1, "^", $1, $3); }
    | s_expr LSHIFT s_expr { $$ = AST::Make<AST::Expr>(@1, "<<", $1, $3); }
    | s_expr RSHIFT s_expr { $$ = AST::Make<AST::Expr>(@1, ">>", $1, $3); }
    | s_expr AND s_expr { $$ = AST::Make<AST::Expr>(@1, "&&", $1, $3); }
    | s_expr UBOUND s_expr {$$ = AST::Make<AST::Expr>(@1, "#", $1, $3); }
    | s_expr UBPLUS s_expr { $$ = AST::Make<AST::Expr>(@1, "#+", $1, $3); }
    | s_expr UBMINUS s_expr { $$ = AST::Make<AST::Expr>(@1, "#-", $1, $3); }
    | s_expr UBSTAR s_expr { $$ = AST::Make<AST::Expr>(@1, "#*", $1, $3); }
    | s_expr UBSLASH s_expr { $$ = AST::Make<AST::Expr>(@1, "#/", $1, $3); }
    | s_expr UBPECET s_expr { $$ = AST::Make<AST::Expr>(@1, "#%", $1, $3); }
    | MINUS s_expr %prec NOT {
        if (auto fp = $2->GetFloat()) {
          auto literal = std::visit([&](auto value) {
            return AST::Make<AST::FloatLiteral>(@1, -value);
          }, fp->value);
          $$ = AST::Make<AST::Expr>(@1, literal);
        } else if (auto integer = $2->GetInt()) {
          auto literal = std::visit([&](auto value) -> AST::ptr<AST::IntLiteral> {
            using T = decltype(value);
            if constexpr (std::is_signed_v<T>)
              if (value == std::numeric_limits<T>::min()) return nullptr;
            return AST::Make<AST::IntLiteral>(@1, static_cast<T>(-value));
          }, integer->value);
          $$ = literal ? AST::Make<AST::Expr>(@1, literal)
                       : AST::Make<AST::Expr>(@1, "-", $2);
        } else {
          $$ = AST::Make<AST::Expr>(@1, "-", $2);
        }
      }
    | NOT s_expr { $$ = AST::Make<AST::Expr>(@1, "!", $2); }
    | TILDE s_expr { $$ = AST::Make<AST::Expr>(@1, "~", $2); }
    | LPAREN s_expr RPAREN {
        // Does String "(0)" represent an indexing operation or an arithmetic operation
        if (!parsing_paren_as_index) {
          $$ = $2;
          break;
        }

        if (auto ref = $2->GetReference()) {
          if (isa<AST::IntLiteral>(ref.get())) {
            $$ = AST::Make<AST::Expr>(@2, AST::Make<AST::IntIndex>(@2, ref));
            break;
          } else if (auto id = dyn_cast<AST::Identifier>(ref.get())) {
            if (!symtab.Exists(id->name))
              Parser::error(id->LOC(),
                "The symbol `" + id->name + "' has not been defined.");

            $$ =  AST::Make<AST::Expr>(@2, AST::Make<AST::IntIndex>(@2, ref));
            break;
          }
        }

        // or else, it is arithmetical
        $$ = $2;
      }
    | s_expr QES s_expr COL s_expr %prec QES {
        $$ = AST::Make<AST::Expr>(@1, "?", $1, $3, $5);
      }
    | s_expr LT s_expr { $$ = AST::Make<AST::Expr>(@1, "<", $1, $3); }
    | s_expr GT s_expr { $$ = AST::Make<AST::Expr>(@1, ">", $1, $3); }
    | s_expr EQ s_expr { $$ = AST::Make<AST::Expr>(@1, "==", $1, $3); }
    | s_expr NE s_expr { $$ = AST::Make<AST::Expr>(@1, "!=", $1, $3); }
    | s_expr LE s_expr { $$ = AST::Make<AST::Expr>(@1, "<=", $1, $3); }
    | s_expr GE s_expr { $$ = AST::Make<AST::Expr>(@1, ">=", $1, $3); }
    | vec_index_expr   { $$ = $1; }
    | vec_fill_expr    { $$ = $1; }
    | vec_load_expr    { $$ = $1; }
    | VEC LEAPTR LT vector_width_expr GT LPAREN data_element COMMA s_expr vec_leaptr_extra_strides RPAREN {
        auto access = VectorizeLastCoordinate($7, $4, @1);
        auto cursor = AST::Make<AST::VectorCursor>(@1, access, $9);
        for (const auto& stride : $10) cursor->AddStride(stride);
        $$ = AST::Make<AST::Expr>(@1, cursor);
      }

    | simple_val       { $$ = AST::Make<AST::Expr>(@1, $1); }
    | ituple_list      { $$ = AST::Make<AST::Expr>(@1, $1); }
    | mdspan_list      { $$ = AST::Make<AST::Expr>(@1, $1); }
    | dataid_expr      { $$ = $1; }
    | subscript_like_expr { $$ = $1; }
    | s_expr LPAREN int_or_id RPAREN {
        $$ = AST::Make<AST::Expr>(@1, "dimof", $1, AST::Make<AST::IntIndex>(@3, $3));
      }
    | UBOUND IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, "ubound", AST::Make<AST::Identifier>(@2, $2));
      }
    | AMP IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, "addrof", AST::Make<AST::Identifier>(@2, $2));
      }
    | AMP data_element {
        $$ = AST::Make<AST::Expr>(@1, "addrof", $2);
      }
    | PPLUS IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, "++", AST::Make<AST::Identifier>(@1, $2));
      }
    | MMINUS IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, "--", AST::Make<AST::Identifier>(@1, $2));
      }
    | IDENTIFIER PPLUS {
        $$ = AST::Make<AST::Expr>(@1, "post++", AST::Make<AST::Identifier>(@1, $1));
      }
    | IDENTIFIER MMINUS {
        $$ = AST::Make<AST::Expr>(@1, "post--", AST::Make<AST::Identifier>(@1, $1));
      }
    | data_element { $$ = AST::Make<AST::Expr>(@1, $1); }
    | call_expr { $$ = $1; }
    | const_sizeof { $$ = AST::MakeIntExpr(@1, $1); }
    | sizeof_expr { $$ = $1; }
    ;

internal_sizeof_expr
    : IDENTIFIER FNSPAN { $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1 + $2)); }
    | int_or_id { $$ = AST::Make<AST::Expr>(@1, $1); }
    | internal_sizeof_expr PLUS internal_sizeof_expr { $$ = AST::Make<AST::Expr>(@1, "+", $1, $3); }
    | internal_sizeof_expr MINUS internal_sizeof_expr { $$ = AST::Make<AST::Expr>(@1, "-", $1, $3); }
    | internal_sizeof_expr STAR internal_sizeof_expr { $$ = AST::Make<AST::Expr>(@1, "*", $1, $3); }
    | internal_sizeof_expr SLASH internal_sizeof_expr { $$ = AST::Make<AST::Expr>(@1, "/", $1, $3); }
    | internal_sizeof_expr PECET internal_sizeof_expr { $$ = AST::Make<AST::Expr>(@1, "%", $1, $3); }
    | CDIV LPAREN internal_sizeof_expr COMMA internal_sizeof_expr RPAREN { $$ = AST::Make<AST::Expr>(@1, "cdiv", $3, $5); }
    ;

sizeof_expr
    : PIPE internal_sizeof_expr PIPE { $$ = AST::Make<AST::Expr>(@1, "sizeof", $2); }
    ;

const_sizeof /* make it immediate values */
    : PIPE S64 PIPE { $$ = 8; }
    | PIPE U64 PIPE { $$ = 8; }
    | PIPE S32 PIPE { $$ = 4; }
    | PIPE U32 PIPE { $$ = 4; }
    | PIPE S16 PIPE { $$ = 2; }
    | PIPE U16 PIPE { $$ = 2; }
    | PIPE S8 PIPE { $$ = 1; }
    | PIPE U8 PIPE { $$ = 1; }
    | PIPE U6 PIPE { $$ = 1; }
    | PIPE S6 PIPE { $$ = 1; }
    | PIPE U4 PIPE { $$ = 1; }
    | PIPE S4 PIPE { $$ = 1; }
    | PIPE U2 PIPE { $$ = 1; }
    | PIPE S2 PIPE { $$ = 1; }
    | PIPE BIN1 PIPE { $$ = 1; }
    | PIPE U1 PIPE { $$ = 1; }
    | PIPE F64 PIPE { $$ = 8; }
    | PIPE TF32 PIPE { $$ = 4; }
    | PIPE F32 PIPE { $$ = 4; }
    | PIPE BF16 PIPE { $$ = 2; }
    | PIPE F16 PIPE { $$ = 2; }
    | PIPE F8_E4M3 PIPE { $$ = 1; }
    | PIPE F8_E5M2 PIPE { $$ = 1; }
    | PIPE F8_UE4M3 PIPE { $$ = 1; }
    | PIPE F8_UE8M0 PIPE { $$ = 1; }
    | PIPE F6_E2M3 PIPE { $$ = 1; }
    | PIPE F6_E3M2 PIPE { $$ = 1; }
    | PIPE F4_E2M1 PIPE { $$ = 1; }
    ;

mdspan_expr
    : mdspan_expr PLUS  mdspan_expr { $$ = AST::Make<AST::Expr>(@1, "+", $1, $3); }
    | mdspan_expr MINUS mdspan_expr { $$ = AST::Make<AST::Expr>(@1, "-", $1, $3); }
    | mdspan_expr STAR  mdspan_expr { $$ = AST::Make<AST::Expr>(@1, "*", $1, $3); }
    | mdspan_expr SLASH mdspan_expr { $$ = AST::Make<AST::Expr>(@1, "/", $1, $3); }
    | mdspan_expr PECET mdspan_expr { $$ = AST::Make<AST::Expr>(@1, "%", $1, $3); }
    | mdspan_operator { $$ = $1; }
    ;

mdspan_operator
    : mdspan_val_expr { $$ = $1; }
    | ituple_list { $$ = AST::Make<AST::Expr>(@1, $1); }
    | integer_value { $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::IntLiteral>(@1, $1)); }
/*    | spanid LPAREN int_or_id RPAREN {
        auto id_expr = AST::MakeIdExpr(@1, $1);
        auto idx = AST::Make<AST::IntIndex>(@3, $3);
        $$ = AST::Make<AST::Expr>(@1, "dimof", id_expr, idx);
      }
    | UBOUND IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, "ubound", AST::Make<AST::Identifier>(@2, $2));
      } */
    ;

unnamed_mdspan_decl
    : mdspan_list       { $$ = $1; }
    | mdspan_derivation { $$ = $1; }
    ;

mdspan_val_expr
    : unnamed_mdspan_decl { $$ = AST::Make<AST::Expr>(@1, $1); }
    | spanid { $$ = AST::MakeIdExpr(@1, $1); }
    ;

dataid_expr
    : IDENTIFIER FNDATA {
        if (ignore_fndata) {
          $$ = AST::MakeIdExpr(@1, $1);
        } else {
          $$ = AST::Make<AST::Expr>(@1, "dataof", AST::MakeIdExpr(@1, $1));
        }
      }
    | IDENTIFIER FNMDATA {
        if (ignore_fndata) {
          $$ = AST::MakeIdExpr(@1, $1);
        } else {
          $$ = AST::Make<AST::Expr>(@1, "mdataof", AST::MakeIdExpr(@1, $1));
        }
      }
    ;

within_block
    : WITH withins stmts_block {
        $$ = AST::Make<AST::WithBlock>(@1);
        $$->withins = $2;
        $$->stmts = $3;
      }
    | WITH withins where_clause stmts_block {
        $$ = AST::Make<AST::WithBlock>(@1);
        $$->withins = $2;
        $$->reqs = $3;
        $$->stmts = $4;
      }
    | FOREACH withins stmts_block {
        $$ = AST::Make<AST::WithBlock>(@1);
        $$->withins = $2;
        // compose the range expression for 'foreach'
        auto mn = AST::Make<AST::MultiValues>(@2);
        for (auto item : $2->AllSubs()) {
          auto wi = cast<AST::WithIn>(item);
          if (wi->with == nullptr) {
            assert(wi->with_matchers != nullptr);
            for (auto wm : wi->with_matchers->AllValues()) {
              auto id = cast<AST::Identifier>(wm);
              mn->Append(AST::Make<AST::RangeExpr>(id->LOC(), id));
            }
          } else
            mn->Append(AST::Make<AST::RangeExpr>(wi->LOC(), wi->with));
        }
        auto fe = AST::Make<AST::ForeachBlock>(@1, mn, $3);
        $$->stmts = AST::Make<AST::MultiNodes>(@3);
        $$->stmts->Append(fe);
      }
      | FOREACH withins COL suffix_exprs stmts_block {
        $$ = AST::Make<AST::WithBlock>(@1);
        $$->withins = $2;
        // compose the range expression for 'foreach'
        auto mv = AST::Make<AST::MultiValues>(@2);
        for (auto item : $2->AllSubs()) {
          auto wi = cast<AST::WithIn>(item);
          if (wi->with == nullptr) {
            assert(wi->with_matchers != nullptr);
            for (auto wm : wi->with_matchers->AllValues()) {
              auto id = cast<AST::Identifier>(wm);
              mv->Append(AST::Make<AST::RangeExpr>(id->LOC(), id));
            }
          } else
            mv->Append(AST::Make<AST::RangeExpr>(wi->LOC(), wi->with));
        }
        auto fe = AST::Make<AST::ForeachBlock>(@1, mv, $4, $5);
        $$->stmts = AST::Make<AST::MultiNodes>(@5);
        $$->stmts->Append(fe);
      }
    ;

inthreads_block
    : INTHDS sync_type LPAREN s_expr RPAREN stmts_block {
        $$ = AST::Make<AST::InThreadsBlock>(@1, $4, $6, $2);
      }
    ;

while_block
    : WHILE LPAREN s_expr RPAREN stmts_block {
        $$ = AST::Make<AST::WhileBlock>(@1, $3, $5);
      }
    ;

if_else_block
    : IF LPAREN s_expr RPAREN stmts_block %prec IF_PREC {
        $$ = AST::Make<AST::IfElseBlock>(@1, $3, $5, nullptr);
      }
    | IF LPAREN call_stmt RPAREN stmts_block %prec IF_PREC {
        $3->SetExpr();
        $$ = AST::Make<AST::IfElseBlock>(@1, MakeExpr($3), $5, nullptr);
      }
    | IF LPAREN s_expr RPAREN stmts_block ELSE stmts_block {
        $$ = AST::Make<AST::IfElseBlock>(@1, $3, $5, $7);
      }
    | IF LPAREN call_stmt RPAREN stmts_block ELSE stmts_block {
        $3->SetExpr();
        $$ = AST::Make<AST::IfElseBlock>(@1, MakeExpr($3), $5, $7);
      }
    | ELSE {
        Parser::error(@1, "'else' without a previous 'if'.");
      }
    ;

withins
    : withins COMMA within {
        $1->Append($3);
        $$ = $1;
      }
    | within {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    ; /* do not allow empty within */

within
    : IDENTIFIER IN mdspan_expr {
        symtab.AddSymbol($1, MakeUnknownType()/*Need inference*/);
        $$ = AST::Make<AST::WithIn>(@1, AST::Make<AST::Identifier>(@1,$1), $3);
      }
    | IDENTIFIER ASSIGN LBRACE with_matchers RBRACE IN mdspan_expr {
        symtab.AddSymbol($1, MakeUnknownType()/*Need inference*/);
        $$ = AST::Make<AST::WithIn>(@1, AST::Make<AST::Identifier>(@1,$1), $7, $4);
        parsing_derivation_decl = false;
        parsing_paren_as_index = false;
      }
    | LBRACE with_matchers RBRACE IN mdspan_expr {
        $$ = AST::Make<AST::WithIn>(@1, $5, $2); // no identifier
        parsing_derivation_decl = false;
        parsing_paren_as_index = false;
      }
    ;

where_clause
    : WHERE where_binds { $$ = $2; }
    ;

where_binds
    : where_binds COMMA where_bind {
        $1->Append($3);
        $$ = $1;
      }
    | where_bind {
        $$ = AST::Make<AST::MultiNodes>(@1);
        $$->Append($1);
      }
    ; /* do not allow empty where_bind */

where_bind
    : IDENTIFIER BIND IDENTIFIER {
        if (!symtab.Exists($1))
          Parser::error(@1, "The symbol '" + $1 + "` has not been defined.");
        if (!symtab.Exists($3))
          Parser::error(@3, "The symbol '" + $1 + "` has not been defined.");

        $$ = AST::Make<AST::WhereBind>(@1, AST::Make<AST::Identifier>(@1, $1),
                                           AST::Make<AST::Identifier>(@3, $3));
      }
    ;

foreach_block
    : FOREACH range_exprs stmts_block {
        $$ = AST::Make<AST::ForeachBlock>(@1, $2, $3);
      }
    | FOREACH range_exprs COL suffix_exprs stmts_block {
        $$ = AST::Make<AST::ForeachBlock>(@1, $2, $4, $5);
      }
    ;

apply_block
    : APPLY LBRACE with_matchers RBRACE IN IDENTIFIER FNSPAN stmts_block {
        // apply {i, j} in frag.span { ... }
        std::vector<std::string> params;
        for (auto wm : $3->AllValues()) {
          auto id = cast<AST::Identifier>(wm);
          params.push_back(id->name);
        }
        auto span_id = AST::Make<AST::Expr>(@6, AST::Make<AST::Identifier>(@6, $6));
        $$ = AST::Make<AST::ApplyBlock>(@1, span_id, std::move(params), $8);
      }
    ;

range_exprs
    : range_exprs COMMA range_expr  {
        $1->Append($3);
        $$ = $1;
      }
    | range_expr {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    ; /* do not allow the empty ivs */

integer_value
    : NUM { $$ = $1; }
    | MINUS NUM { $$ = -$2; }
    ;

index_or_none
    : integer_value { $$ = $1; }
    | %empty { $$ = GetInvalidBound(); }
    ;

bound_expr
    : s_expr { $$ = $1; }
    | %empty { $$ = nullptr; }
    ;

range_expr
    /* explicit local name: foreach c=b, foreach c=b(lb:ub), foreach c=b(lb:ub:step) */
    : IDENTIFIER ASSIGN IDENTIFIER {
        $$ = AST::Make<AST::RangeExpr>(@1,
               AST::Make<AST::Identifier>(@1, $1),
               AST::Make<AST::Identifier>(@3, $3),
               nullptr, nullptr);
      }
    | IDENTIFIER ASSIGN IDENTIFIER LPAREN bound_expr COL bound_expr RPAREN {
        $$ = AST::Make<AST::RangeExpr>(@1,
               AST::Make<AST::Identifier>(@1, $1),
               AST::Make<AST::Identifier>(@3, $3),
               $5, $7);
      }
    | IDENTIFIER ASSIGN IDENTIFIER LPAREN bound_expr COL bound_expr COL index_or_none RPAREN {
        $$ = AST::Make<AST::RangeExpr>(@1,
               AST::Make<AST::Identifier>(@1, $1),
               AST::Make<AST::Identifier>(@3, $3),
               $5, $7, $9);
      }
    /* existing forms (sugar: iv == range_var) */
    | IDENTIFIER { $$ = AST::Make<AST::RangeExpr>(@1, AST::Make<AST::Identifier>(@1, $1)); }
    | IDENTIFIER LPAREN bound_expr COL bound_expr RPAREN {
        $$ = AST::Make<AST::RangeExpr>(@1, AST::Make<AST::Identifier>(@1, $1), $3, $5);
      }
    | IDENTIFIER LPAREN bound_expr COL bound_expr COL index_or_none RPAREN {
        $$ = AST::Make<AST::RangeExpr>(@1, AST::Make<AST::Identifier>(@1, $1), $3, $5, $7);
      }
    ;

tdma
    : DMA { $$ = false; }
    | TMA { $$ = true; }
    ;

dma_attrib
    : dma_attrib SWIZZLE swiz_mode {
        $1.sw_mode = $3;
        $1.explicit_swizzle = true;
        $$ = $1;
      }
    | dma_attrib SPARSE { $1.is_sparse = true; $$ = $1; }
    | dma_attrib SPARSE LT integer_value COL integer_value GT {
        $1.is_sparse = true;
        $1.sparse_n = $4;
        $1.sparse_m = $6;
        $$ = $1;
      }
    | dma_attrib SPARSE LT integer_value COMMA integer_value GT {
        $1.is_sparse = true;
        $1.sparse_n = $4;
        $1.sparse_m = $6;
        $$ = $1;
      }
    | dma_attrib ZFILL { $1.zfill = true; $$ = $1; }
    | dma_attrib PROMOTE LT promote_value GT {
        $1.l2_promote_bytes = $4;
        $$ = $1;
      }
    | dma_attrib MULTICAST { $1.multicast = true; $$ = $1; }
    | dma_attrib EVICT_FIRST {
        if ($1.explicit_swizzle)
          Parser::error(@2,
                        "TMA eviction modifier must precede '.swiz'.");
        if ($1.l2_cache_hint != TMAL2CacheHint::NONE)
          Parser::error(@2, "only one TMA eviction modifier is allowed.");
        $1.l2_cache_hint = TMAL2CacheHint::EVICT_FIRST;
        $$ = $1;
      }
    | dma_attrib EVICT_LAST {
        if ($1.explicit_swizzle)
          Parser::error(@2,
                        "TMA eviction modifier must precede '.swiz'.");
        if ($1.l2_cache_hint != TMAL2CacheHint::NONE)
          Parser::error(@2, "only one TMA eviction modifier is allowed.");
        $1.l2_cache_hint = TMAL2CacheHint::EVICT_LAST;
        $$ = $1;
      }
    | %empty {}
    ;

tdma_async
    : ASYNC {
      $$ = AST::DMAAsync(true);
     }
    | %empty {
      $$ = AST::DMAAsync(false);
     }
    ;

dma_stmt
    : IDENTIFIER ASSIGN tdma dma_operation dma_config tdma_async dma_attrib chunkat_expr TRANS chunkat_or_storage_or_select note_pl {
        if ($4 == ".load" && !$3)
          Parser::error(@4, "'.load' is a TMA-only operation.");
        if ($7.l2_cache_hint != TMAL2CacheHint::NONE &&
            (!$3 || $4 != ".load"))
          Parser::error(
              @4, "TMA L2 eviction modifiers are only valid on 'tma.load'.");
        symtab.AddSymbol($1, MakeDummyFutureType($6.Async()));
        auto d = AST::Make<AST::DMA>(@3, $4, $1, $8, $10, $6, $7, $3, $5);
        if ($11.level != ParallelLevel::NONE) d->SetLevel($11.level);
        $$ = d;
      }
    | IDENTIFIER ASSIGN tdma dma_operation dma_config tdma_async dma_attrib chunkat_expr TRANS chunkat_or_storage_or_select CHAIN IDENTIFIER note_pl {
        if ($4 == ".load" && !$3)
          Parser::error(@4, "'.load' is a TMA-only operation.");
        if ($7.l2_cache_hint != TMAL2CacheHint::NONE &&
            (!$3 || $4 != ".load"))
          Parser::error(
              @4, "TMA L2 eviction modifiers are only valid on 'tma.load'.");
        symtab.AddSymbol($1, MakeDummyFutureType($6.Async()));
        auto d = AST::Make<AST::DMA>(@3, $4, $1, $12, $8, $10, $6, $7, $3, $5);
        if ($13.level != ParallelLevel::NONE) d->SetLevel($13.level);
        $$ = d;
      }
    | tdma dma_operation dma_config tdma_async dma_attrib chunkat_expr TRANS chunkat_or_storage_or_select note_pl {
        if ($2 == ".load" && !$1)
          Parser::error(@2, "'.load' is a TMA-only operation.");
        if ($5.l2_cache_hint != TMAL2CacheHint::NONE &&
            (!$1 || $2 != ".load"))
          Parser::error(
              @2, "TMA L2 eviction modifiers are only valid on 'tma.load'.");
        auto d = AST::Make<AST::DMA>(@1, $2, "", $6, $8, $4, $5, $1, $3);
        if ($9.level != ParallelLevel::NONE) d->SetLevel($9.level);
        $$ = d;
      }
    | tdma dma_operation dma_config tdma_async dma_attrib chunkat_expr TRANS chunkat_or_storage_or_select CHAIN IDENTIFIER note_pl {
        if ($2 == ".load" && !$1)
          Parser::error(@2, "'.load' is a TMA-only operation.");
        if ($5.l2_cache_hint != TMAL2CacheHint::NONE &&
            (!$1 || $2 != ".load"))
          Parser::error(
              @2, "TMA L2 eviction modifiers are only valid on 'tma.load'.");
        auto d = AST::Make<AST::DMA>(@1, $2, "", $10, $6, $8, $4, $5, $1, $3);
        if ($11.level != ParallelLevel::NONE) d->SetLevel($11.level);
        $$ = d;
      }
    | IDENTIFIER ASSIGN tdma NONE {
        symtab.AddSymbol($1, MakePlaceHolderFutureType());
        $$ = AST::Make<AST::DMA>(@1, $1, $3);
      }
    ;

buffer_map_stmt
    : IDENTIFIER ASSIGN chunkat_expr MAP LT STORAGE GT LPAREN s_expr COMMA s_expr RPAREN {
        symtab.AddSymbol($1, MakePlaceHolderFutureType());
        $$ = AST::Make<AST::BufferMap>(@3, AST::BufferMapKind::MAP, $6,
                                        $1, $3, $9, $11);
      }
    | IDENTIFIER ASSIGN chunkat_expr REMAP LT STORAGE GT LPAREN s_expr COMMA s_expr RPAREN {
        symtab.AddSymbol($1, MakePlaceHolderFutureType());
        $$ = AST::Make<AST::BufferMap>(@3, AST::BufferMapKind::REMAP, $6,
                                        $1, $3, $9, $11);
      }
    ;

dma_operation
    : COPY { $$ = $1; }
    | LOAD { $$ = $1; }
    | PAD  { $$ = $1; }
    | TRANSPOSE { $$ = $1; }
    ;

dma_config
    : LT LBRACE value_list RBRACE COMMA LBRACE value_list RBRACE COMMA LBRACE value_list RBRACE COMMA signed_simple_val GT {
        auto pc = AST::Make<PadConfig>();
        $3->SetDelimiter(", ");
        pc->pad_low = $3;
        $7->SetDelimiter(", ");
        pc->pad_high = $7;
        $11->SetDelimiter(", ");
        pc->pad_mid = $11;
        pc->SetPadValue(AST::Make<AST::Expr>($14->LOC(), $14));
        $$ = pc;
      }
    | LT iv_list GT {
        auto tc = AST::Make<TransposeConfig>();
        for (auto value : $2->values)
          tc->dim_values.push_back(cast<AST::IntLiteral>(value)->Val());
        $$ = tc;
    }
    | %empty { $$ = nullptr; }
    ;

swiz_value
    : NUM {
        switch($1) {
        case 128: $$ = SwizMode::B128; break;
        case 64: $$ = SwizMode::B64; break;
        case 32: $$ = SwizMode::B32; break;
        default: {
          Parser::error(@1, "swizzle value must be 128, 64, or 32");
          YYERROR;
        }
        }
      }
    ;

promote_value
    : NUM {
        switch ($1) {
        case 64:
        case 128:
        case 256: $$ = $1; break;
        default:
          Parser::error(@1, "L2 promote size must be 64, 128, or 256");
          YYERROR;
        }
      }
    ;

swiz_mode
    : LT swiz_value GT { $$ = $2; }
    | %empty { $$ = SwizMode::NONE; }
    ;

sync_type
    : %empty { $$ = false; }
    | ASYNC { $$ = true; }
    ;

chunkat_or_storage_or_select
    : { ignore_fndata = true; } chunkat_expr { $$ = $2; ignore_fndata = false; }
    | scoped_storage { $$ = AST::Make<AST::Memory>(@1, $1); }
    | select_expr  { $$ = $1; }
    ;

chunkat_expr
    : subdata_expr { $$ = $1; }
    | ids_expr {
        auto ide = ElementMultiValues($1);
        $$ = AST::Make<AST::ChunkAt>(@1, ide.first, ide.second);
      }
    ;

spanned_ops
    : spanned_ops spanned_op {
        if ($2 != nullptr) $1.push_back($2);
        $$ = $1;
      }
    | spanned_ops SQZ LPAREN RPAREN {
        $1.push_back(AST::Make<AST::SOP::Squeeze>(@2));
        $$ = $1;
      }
    | spanned_op {
        $$ = std::vector<ptr<AST::SpannedOperation>>();
        if ($1 != nullptr) $$.push_back($1);
      }
    ;

step_list
    : STEP LPAREN value_list RPAREN {
        $3->SetDelimiter(", ");
        $$ = $3;
      }
    ;

opt_step_list
    : step_list { $$ = $1; }
    | %empty { $$ = nullptr; }
    ;

opt_stride_list
    : COL value_list {
        $2->SetDelimiter(", ");
        $$ = $2;
      }
    | %empty { $$ = nullptr; }
    ;

shape_stride
    : value_list opt_stride_list {
        $1->SetDelimiter(", ");
        $$ = std::make_pair($1, $2);
      }
    ;

at_list
    : AT LPAREN value_list RPAREN {
        $3->SetDelimiter(", ");
        $$ = $3;
      }
    ;

opt_at_list
    : at_list { $$ = $1; }
    | %empty { $$ = nullptr; }
    ;

opt_from_list
    : FROM LPAREN value_list RPAREN  {
        $3->SetDelimiter(", ");
        $$ = $3;
      }
    | %empty { $$ = nullptr; }
    ;

spanned_op
    : CHUNKAT LPAREN value_list RPAREN {
        auto ds = DeSugerDimensions($3, true, true);
        if (ds == nullptr) {
          Choreo::info(@3, "no tiling is applied.");
          $$ = nullptr;
        }
        else {
          $3->SetDelimiter(", ");
          $$ = AST::Make<AST::SOP::TileAt>(@1, UBoundAll(ds), $3);
        }
      }
    | CHUNK LPAREN value_list RPAREN AT LPAREN value_list RPAREN {
        auto ds = DeSugerDimensions($3);
        $7->SetDelimiter(", ");
        $$ = AST::Make<AST::SOP::TileAt>(@1, UBoundAll(ds, true), $7);
      }
    | SUBSPAN LPAREN shape_stride RPAREN opt_step_list opt_at_list {
        auto ds = DeSugerDimensions($3.first, false);
        $$ = AST::Make<AST::SOP::SubSpan>(@1, ds, $6, $5, $3.second);
      }
    | MODSPAN LPAREN shape_stride RPAREN opt_step_list opt_at_list {
        auto ds = DeSugerDimensions($3.first, false);
        $$ = AST::Make<AST::SOP::SubSpan>(@1, ds, $6, $5, $3.second, true);
      }
    | FNSPANAS LPAREN g_value_list RPAREN {
        $3->SetDelimiter(", ");
        $$ = AST::Make<AST::SOP::Reshape>(@1, $3);
      }
    | VIEW LPAREN shape_stride RPAREN opt_from_list {
        auto ds = DeSugerDimensions($3.first, false);
        $$ = AST::Make<AST::SOP::View>(@1, ds, $5, $3.second);
      }
    ;

subdata_expr
    : ids_expr spanned_ops {
        auto ide = ElementMultiValues($1);
        $$ = AST::Make<AST::ChunkAt>(@1, ide.first, ide.second, $2);
      }
    ;

// check sema later
frag_expr
    : subscript_like_expr { 
        $$ = $1;
        ptr<AST::Expr> cur = $$;
        while (cur->GetOp() == Op::ElemOf) {
          cur->AddNote("mma_frag");
          if (isa<AST::Identifier>(cur->GetL())) break;
          cur = cast<AST::Expr>(cur->GetL());
        }
      }
    | IDENTIFIER {
        $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
      }
    ;

mma_exec_operand_expr
    : frag_expr { $$ = $1; }
  | subdata_expr { $$ = AST::Make<AST::Expr>(@1, $1); }
    ;

mma_stmt
    : IDENTIFIER ASSIGN MMA FILL s_expr {
        auto fexpr = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
        auto op = AST::Make<AST::MMAOperation>(fexpr, $5, true);
        symtab.AddSymbol($1, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | FRAG IDENTIFIER optional_array_dims LBRACE s_expr RBRACE {
        // decl
        auto fexpr = AST::Make<AST::Expr>(@2, AST::Make<AST::Identifier>(@2, $2));
        auto op = AST::Make<AST::MMAOperation>(fexpr, $5, true);
        op->SetFillingArrayDims($3);
        symtab.AddSymbol($2, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | FRAG DOT fundamental_type IDENTIFIER optional_array_dims LBRACE s_expr RBRACE {
        // decl
        auto fexpr = AST::Make<AST::Expr>(@4, AST::Make<AST::Identifier>(@4, $4));
        auto op = AST::Make<AST::MMAOperation>(fexpr, $7, true, $3);
        op->SetFillingArrayDims($5);
        symtab.AddSymbol($4, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | IDENTIFIER ASSIGN MMA FILL DOT fundamental_type s_expr {
        auto fexpr = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
        auto op = AST::Make<AST::MMAOperation>(fexpr, $7, true, $6);
        symtab.AddSymbol($1, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA FILL frag_expr COMMA s_expr {
        auto op = AST::Make<AST::MMAOperation>($3, $5, false, BaseType::UNKSCALAR);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | IDENTIFIER ASSIGN MMA LOAD sync_type chunkat_expr {
        auto fexpr = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
        auto op = AST::Make<AST::MMAOperation>($6, fexpr, $5);
        symtab.AddSymbol($1, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | IDENTIFIER ASSIGN MMA LOAD DOT FRAG sync_type chunkat_expr {
        // mma.load.frag is the explicit spelling of the existing
        // memory-to-register fragment load. Keep the AST identical to
        // mma.load so all current passes and targets share its semantics.
        auto fexpr = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
        auto op = AST::Make<AST::MMAOperation>($8, fexpr, $7);
        symtab.AddSymbol($1, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | IDENTIFIER ASSIGN MMA LOAD SWIZZLE swiz_mode sync_type chunkat_expr {
        auto fexpr = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
        auto op = AST::Make<AST::MMAOperation>($8, fexpr, $7, $6, true);
        symtab.AddSymbol($1, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | IDENTIFIER ASSIGN MMA LOAD DOT FRAG SWIZZLE swiz_mode sync_type chunkat_expr {
        auto fexpr = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1));
        auto op = AST::Make<AST::MMAOperation>($10, fexpr, $9, $8, true);
        symtab.AddSymbol($1, MakeUnknownType());
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA LOAD chunkat_expr COMMA frag_expr {
        auto op = AST::Make<AST::MMAOperation>(AST::MMAOperation::LoadRTag{}, $3, $5, false);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA mma_exec_method frag_expr COMMA mma_exec_operand_expr COMMA mma_exec_operand_expr {
        auto op = AST::Make<AST::MMAOperation>($2, $3, $5, $7);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | IDENTIFIER ASSIGN MMA mma_exec_method ASYNC frag_expr COMMA mma_exec_operand_expr COMMA mma_exec_operand_expr {
        auto op = AST::Make<AST::MMAOperation>($4, $6, $8, $10);
        auto future = AST::Make<AST::Expr>(
            @1, AST::Make<AST::Identifier>(@1, $1));
        op->SetExecFuture(future);
        symtab.AddSymbol(
            $1, MakeOperationFutureType(AsyncOperationKind::MMA));
        $$ = AST::Make<AST::MMA>(@3, op);
      }
    | MMA mma_exec_method SCALE frag_expr COMMA mma_exec_operand_expr COMMA mma_exec_operand_expr COMMA chunkat_expr COMMA s_expr {
        auto op = AST::Make<AST::MMAOperation>($2, $4, $6, $8, $10, $12);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA mma_exec_method SPARSE frag_expr COMMA mma_exec_operand_expr COMMA mma_exec_operand_expr COMMA frag_expr {
        auto op = AST::Make<AST::MMAOperation>($2, $4, $6, $8, $10, true);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA mma_exec_method SPARSE frag_expr COMMA mma_exec_operand_expr COMMA mma_exec_operand_expr {
        auto op = AST::Make<AST::MMAOperation>($2, $4, $6, $8, true);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA STORE frag_expr COMMA chunkat_expr {
        auto op = AST::Make<AST::MMAOperation>($3, $5);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA STORE ASYNC frag_expr COMMA chunkat_expr {
        auto op = AST::Make<AST::MMAOperation>($4, $6);
        op->SetStoreAsync();
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA STORE TRANSPOSE frag_expr COMMA chunkat_expr {
        auto op = AST::Make<AST::MMAOperation>($4, $6, true);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA STORE MASK frag_expr COMMA chunkat_expr COMMA s_expr COMMA s_expr {
        auto op = AST::Make<AST::MMAOperation>($4, $6, false, $8, $10);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA STORE MASK frag_expr COMMA chunkat_expr COMMA s_expr {
        auto op = AST::Make<AST::MMAOperation>($4, $6, false, $8, nullptr);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA STORE TOCAST LT fundamental_type GT LPAREN frag_expr RPAREN COMMA chunkat_expr {
        // Explicit spelling of the store-boundary conversion. The type must
        // match the destination element type; it does not request a second
        // conversion (checked in early semantics).
        auto ce = AST::Make<AST::CastExpr>(@3, $8);
        ce->SetTo($5);
        ce->SetExplicit(true);
        auto op = AST::Make<AST::MMAOperation>(ce, $11);
        $$ = AST::Make<AST::MMA>(@1, op);
      }
    | MMA SCALE frag_expr COMMA chunkat_expr COMMA s_expr {
      auto op = AST::Make<AST::MMAOperation>($3, $5, $7);
      $$ = AST::Make<AST::MMA>(@1, op);
    }
    ;

mma_exec_method
    : ROW COLUMN    { $$ = AST::MMAOperation::ROW_COL; }
    | ROW ROW       { $$ = AST::MMAOperation::ROW_ROW; }
    | COLUMN COLUMN { $$ = AST::MMAOperation::COL_COL; }
    | COLUMN ROW    { $$ = AST::MMAOperation::COL_ROW; }
    ;

mma_issue_order
    : NUM {
        if ($1 < 0) {
          error(@1, "mma issue order entries must be non-negative");
          YYABORT;
        }
        $$ = {$1};
      }
    | mma_issue_order COMMA NUM {
        if ($3 < 0) {
          error(@3, "mma issue order entries must be non-negative");
          YYABORT;
        }
        $1.push_back($3);
        $$ = std::move($1);
      }
    ;

mma_schedule_attribute
    : DLBRAKT IDENTIFIER LPAREN IDENTIFIER LPAREN mma_issue_order RPAREN RPAREN RBRAKT RBRAKT {
        if ($2 != "schedule") {
          error(@2, "expected 'schedule' statement attribute");
          YYERROR;
        }
        if ($4 != "k_tiles") {
          error(@4, "expected 'k_tiles' inside the MMA schedule attribute");
          YYERROR;
        }
        $$ = std::move($6);
      }
    ;

// A reduce destination may name a window of a buffer (`acc.subspan(R)`), so it
// accepts the same spanned-operation suffix as a DMA operand. It stays a
// separate nonterminal from `frag_expr`: the MMA rules also use `frag_expr`, and
// widening it there introduces conflicts.
reduce_dst_expr
    : frag_expr { $$ = $1; }
    | ids_expr spanned_ops {
        auto ide = ElementMultiValues($1);
        $$ = AST::Make<AST::Expr>(
            @1, AST::Make<AST::ChunkAt>(@1, ide.first, ide.second, $2));
      }
    ;

frag_stmt
    : REDUCE_MAX_STMT LPAREN reduce_dst_expr COMMA frag_expr COMMA integer_value RPAREN {
        $$ = AST::Make<AST::FragReduce>(@1, AST::FragReduceOp::MAX, $5, $3, $7);
      }
    | REDUCE_SUM_STMT LPAREN reduce_dst_expr COMMA frag_expr COMMA integer_value RPAREN {
        $$ = AST::Make<AST::FragReduce>(@1, AST::FragReduceOp::SUM, $5, $3, $7);
      }
    | REDUCE_MIN_STMT LPAREN reduce_dst_expr COMMA frag_expr COMMA integer_value RPAREN {
        $$ = AST::Make<AST::FragReduce>(@1, AST::FragReduceOp::MIN, $5, $3, $7);
      }
    | REDUCE_PROD_STMT LPAREN reduce_dst_expr COMMA frag_expr COMMA integer_value RPAREN {
        $$ = AST::Make<AST::FragReduce>(@1, AST::FragReduceOp::PROD, $5, $3, $7);
      }
    | ALL_REDUCE_SUM_STMT LPAREN frag_expr RPAREN {
        $$ = AST::Make<AST::FragReduce>(
            @1, AST::FragReduceOp::ALL_REDUCE_SUM, $3, $3, -1);
      }
    | COPY_STMT LPAREN frag_expr COMMA frag_expr RPAREN {
        $$ = AST::Make<AST::FragTransfer>(@1, AST::FragTransferKind::COPY, $3, $5);
      }
    ;

// Keep '>' out of the width expression grammar so it closes vec.index.
vector_width_expr
    : NUM { $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::IntLiteral>(@1, $1)); }
    | IDENTIFIER { $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@1, $1)); }
    | const_sizeof { $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::IntLiteral>(@1, $1)); }
    | vector_width_expr PLUS vector_width_expr { $$ = AST::Make<AST::Expr>(@1, "+", $1, $3); }
    | vector_width_expr MINUS vector_width_expr { $$ = AST::Make<AST::Expr>(@1, "-", $1, $3); }
    | vector_width_expr STAR vector_width_expr { $$ = AST::Make<AST::Expr>(@1, "*", $1, $3); }
    | vector_width_expr SLASH vector_width_expr { $$ = AST::Make<AST::Expr>(@1, "/", $1, $3); }
    | vector_width_expr PECET vector_width_expr { $$ = AST::Make<AST::Expr>(@1, "%", $1, $3); }
    | MINUS vector_width_expr %prec NOT { $$ = AST::Make<AST::Expr>(@1, "-", $2); }
    | LPAREN vector_width_expr RPAREN { $$ = $2; }
    ;

vec_index_expr
    : VEC vec_index_keyword LT vector_width_expr GT {
        if (auto literal = AST::GetIntLiteral($4); literal && literal->Val() <= 1) {
          error(@4, "vector lane count must be at least 2");
          YYERROR;
        }
        $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::VectorIndex>(@1, $4));
      }
    | VEC vec_index_keyword LT vector_width_expr GT LPAREN s_expr RPAREN {
        if (auto literal = AST::GetIntLiteral($4); literal && literal->Val() <= 1) {
          error(@4, "vector lane count must be at least 2");
          YYERROR;
        }
        auto one = AST::Make<AST::Expr>(
            @1, AST::Make<AST::IntLiteral>(@1, static_cast<int>(1)));
        $$ = AST::Make<AST::Expr>(
            @1, AST::Make<AST::VectorIndex>(@1, $4, $7, one));
      }
    | VEC vec_index_keyword LT vector_width_expr GT LPAREN s_expr COMMA s_expr RPAREN {
        if (auto literal = AST::GetIntLiteral($4); literal && literal->Val() <= 1) {
          error(@4, "vector lane count must be at least 2");
          YYERROR;
        }
        $$ = AST::Make<AST::Expr>(
            @1, AST::Make<AST::VectorIndex>(@1, $4, $7, $9));
      }
    ;

vec_index_keyword
    : INDEX { $$ = $1; }
    | IOTA  { $$ = $1; }
    ;

vec_fill_expr
    : VEC FILL LT vector_width_expr GT LPAREN s_expr RPAREN {
        if (auto literal = AST::GetIntLiteral($4); literal && literal->Val() <= 1) {
          error(@4, "vector lane count must be at least 2");
          YYERROR;
        }
        auto zero = AST::Make<AST::Expr>(
            @1, AST::Make<AST::IntLiteral>(@1, static_cast<int>(0)));
        $$ = AST::Make<AST::Expr>(
            @1, AST::Make<AST::VectorIndex>(@1, $4, $7, zero));
      }
    ;

vec_load_expr
    : VEC LOAD LPAREN IDENTIFIER RPAREN {
        auto cursor = AST::Make<AST::VectorCursorMemory>(
            @1, AST::VectorCursorMemory::Kind::Load,
            AST::Make<AST::Identifier>(@4, $4));
        $$ = AST::Make<AST::Expr>(@1, cursor);
      }
    | VEC LOAD LPAREN data_element RPAREN {
        auto load = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Load, $4);
        load->SetLengthKind(pctx.LegacyVecSyntax()
                                ? VectorLengthKind::LegacyInferred
                                : VectorLengthKind::Inferred);
        $$ = AST::Make<AST::Expr>(@1, load);
      }
    | VEC LOAD LPAREN data_element COMMA s_expr COMMA s_expr RPAREN {
        auto load = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Load, $4, nullptr, $6, $8);
        load->SetLengthKind(pctx.LegacyVecSyntax()
                                ? VectorLengthKind::LegacyInferred
                                : VectorLengthKind::Inferred);
        $$ = AST::Make<AST::Expr>(@1, load);
      }
    | VEC LOAD LT vector_width_expr GT LPAREN data_element RPAREN {
        auto access = VectorizeLastCoordinate($7, $4, @1);
        auto load = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Load, access);
        load->SetLengthKind(VectorLengthKind::Explicit);
        $$ = AST::Make<AST::Expr>(@1, load);
      }
    | VEC LOAD LT vector_width_expr GT LPAREN data_element COMMA s_expr COMMA s_expr RPAREN {
        auto access = VectorizeLastCoordinate($7, $4, @1);
        auto load = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Load, access, nullptr, $9, $11);
        load->SetLengthKind(VectorLengthKind::Explicit);
        $$ = AST::Make<AST::Expr>(@1, load);
      }
    ;

legacy_vec_load_expr
    : VEC LOAD data_element {
        if (!pctx.LegacyVecSyntax()) {
          error(@1, "vec.load without parentheses requires "
                    "-fvec-syntax=legacy; use vec.load(...)");
          YYERROR;
        }
        auto load = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Load, $3);
        $$ = AST::Make<AST::Expr>(@1, load);
      }
    | VEC LOAD data_element COMMA s_expr COMMA s_expr {
        if (!pctx.LegacyVecSyntax()) {
          error(@1, "vec.load without parentheses requires "
                    "-fvec-syntax=legacy; use vec.load(...)");
          YYERROR;
        }
        auto load = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Load, $3, nullptr, $5, $7);
        $$ = AST::Make<AST::Expr>(@1, load);
      }
    ;

vec_load_assignment
    : IDENTIFIER ASSIGN legacy_vec_load_expr {
        if (!symtab.Exists($1)) {
          symtab.AddSymbol($1, MakeUnknownType());
          $$ = AST::Make<AST::NamedVariableDecl>(
              @1, $1, AST::Make<AST::DataType>(@1, BaseType::UNKNOWN),
              nullptr, $3);
        } else {
          $$ = AST::Make<AST::Assignment>(@2, $1, $3);
        }
      }
    ;

vec_leaptr_extra_strides
    : %empty { $$ = std::vector<AST::ptr<AST::Expr>>(); }
    | vec_leaptr_extra_strides COMMA s_expr {
        $$ = $1;
        $$.push_back($3);
      }
    ;

vec_cursor_stride_stmt
    : VEC STRIDE LT vector_width_expr GT LPAREN IDENTIFIER RPAREN {
        auto literal = AST::GetIntLiteral($4);
        if (!literal) {
          error(@4, "vector cursor stride slot must be an integer literal.");
          YYERROR;
        }
        if (literal->Val() < 0) {
          error(@4, "vector cursor stride slot must be non-negative.");
          YYERROR;
        }
        $$ = AST::Make<AST::VectorCursorStride>(
            @1, AST::Make<AST::Identifier>(@7, $7),
            static_cast<size_t>(literal->Val()));
      }
    ;

vec_store_stmt
    : VEC STORE LPAREN IDENTIFIER COMMA s_expr RPAREN {
        $$ = AST::Make<AST::VectorCursorMemory>(
            @1, AST::VectorCursorMemory::Kind::Store,
            AST::Make<AST::Identifier>(@4, $4), $6);
      }
    | VEC STORE LPAREN data_element COMMA s_expr RPAREN {
        auto store = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Store, $4, $6);
        store->SetLengthKind(pctx.LegacyVecSyntax()
                                 ? VectorLengthKind::LegacyInferred
                                 : VectorLengthKind::Inferred);
        $$ = store;
      }
    | VEC STORE LPAREN data_element COMMA s_expr COMMA s_expr RPAREN {
        auto store = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Store, $4, $6, $8);
        store->SetLengthKind(pctx.LegacyVecSyntax()
                                 ? VectorLengthKind::LegacyInferred
                                 : VectorLengthKind::Inferred);
        $$ = store;
      }
    | VEC STORE LT vector_width_expr GT LPAREN data_element COMMA s_expr RPAREN {
        auto access = VectorizeLastCoordinate($7, $4, @1);
        auto store = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Store, access, $9);
        store->SetLengthKind(VectorLengthKind::Explicit);
        $$ = store;
      }
    | VEC STORE LT vector_width_expr GT LPAREN data_element COMMA s_expr COMMA s_expr RPAREN {
        auto access = VectorizeLastCoordinate($7, $4, @1);
        auto store = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Store, access, $9, $11);
        store->SetLengthKind(VectorLengthKind::Explicit);
        $$ = store;
      }
    | VEC STORE data_element COMMA s_expr {
        if (!pctx.LegacyVecSyntax()) {
          error(@1, "vec.store without parentheses requires "
                    "-fvec-syntax=legacy; use vec.store(...)");
          YYERROR;
        }
        $$ = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Store, $3, $5);
      }
    | VEC STORE data_element COMMA s_expr COMMA s_expr {
        if (!pctx.LegacyVecSyntax()) {
          error(@1, "vec.store without parentheses requires "
                    "-fvec-syntax=legacy; use vec.store(...)");
          YYERROR;
        }
        $$ = AST::Make<AST::VectorMemory>(
            @1, AST::VectorMemory::Kind::Store, $3, $5, $7);
      }
    ;


data_element
    : subscript_like_expr AT LPAREN data_indices RPAREN {
        auto ide = ElementMultiValues($1);
        $$ = AST::Make<AST::DataAccess>(@1, ide.first, $4, false, ide.second);
      }
    | IDENTIFIER AT LPAREN data_indices RPAREN {
        $$ = AST::Make<AST::DataAccess>(@1, AST::Make<AST::Identifier>(@1, $1), $4);
      }
    | IDENTIFIER FNDATA AT LPAREN data_indices RPAREN {
        $$ = AST::Make<AST::DataAccess>(@1, AST::Make<AST::Identifier>(@1, $1+$2), $5);
      }
    | IDENTIFIER FNMDATA AT LPAREN data_indices RPAREN {
        $$ = AST::Make<AST::DataAccess>(@1, AST::Make<AST::Identifier>(@1, $1+$2), $5);
      }
    ;

data_indices
    : s_expr {
        $$ = AST::Make<AST::MultiValues>(@1);
        $$->Append($1);
      }
    | data_indices COMMA s_expr {
        $1->Append($3);
        $$ = $1;
      }
    ;

select_expr
    : SELECT LPAREN s_expr COMMA value_list RPAREN {
        $5->SetDelimiter(", ");
        $$ = AST::Make<AST::Select>(@1, $3, $5);
      }
    ;

iv_list
    : iv_list COMMA NUM {
        $1->Append(AST::Make<AST::IntLiteral>(@3, $3));
        $$ = $1;
      }
    | NUM {
        $$ = AST::Make<AST::MultiValues>(@1, ", ");
        $$->Append(AST::Make<AST::IntLiteral>(@1, $1));
      }
    ;

id_list
    : id_list COMMA IDENTIFIER {
        $1->Append(AST::Make<AST::Identifier>(@3, $3));
        $$ = $1;
      }
    | IDENTIFIER {
        $$ = AST::Make<AST::MultiValues>(@1, ", ");
        $$->Append(AST::Make<AST::Identifier>(@1, $1));
      }
    ;

device_passables
    : %empty {
        $$ = AST::Make<AST::MultiValues>(loc, ", ");
      }
    | device_passable {
        $$ = AST::Make<AST::MultiValues>(@1, ", ");
        $$->Append($1);
      }
    | device_passables COMMA device_passable {
        $1->Append($3);
        $$ = $1;
      }
    ;

device_passable
    : s_expr { $$ = $1; }
    | subdata_expr { $$ = AST::Make<AST::Expr>(@1, $1); }
    | NULLPTR { $$ = AST::Make<AST::Nullptr>(@1); }
    ;

returnable
    : s_expr { $$ = $1; }
    ;

with_matchers /* TODO: this special case is pattern-match ids for with-block */
    : with_matchers COMMA IDENTIFIER {
        $1->Append(AST::Make<AST::Identifier>(@3, $3));
        symtab.AddSymbol($3, MakeIntegerType()); /* in withins, this values should be int only */
        $$ = $1;
      }
    | IDENTIFIER {
        $$ = AST::Make<AST::MultiValues>(@1, ", ");
        symtab.AddSymbol($1, MakeIntegerType()); /* in withins, this values should be int only */
        $$->Append(AST::Make<AST::Identifier>(@1, $1));
      }
    ;

ids_expr /* enforce: either a ref to id or a subscription */
    : s_expr {
        if ($1->IsReference()) {
          if ($1->GetSymbol()) {
            $$ = $1;
          } else if (auto access = dyn_cast<AST::DataAccess>($1->GetR());
                     access && access->AccessElement() &&
                     access->indices->Count() == 1) {
            // Keep generation-aware event access distinct from normal array
            // indexing. Semantic checking below rejects non-events.
            $$ = AST::Make<AST::Expr>(
                $1->LOC(), "elemof",
                AST::Make<AST::Identifier>(access->data->LOC(),
                                           access->data->name),
                access->indices->ValueAt(0));
            $$->AddNote(AST::event_generation_at_note);
          } else {
            Parser::error($1->LOC(), "expect a symbol but got a " +
                                           $1->GetR()->TypeNameString() + ".");
            YYERROR;
          }
        } else if ($1->op == "dataof") {  // ignore the dataof
          auto er = cast<AST::Expr>($1->GetR());
          if ((er->op == "elemof") || (er->GetSymbol()))
            $$ = er;
          else {
            Parser::error($1->LOC(), "expect a subscription but got a " + $1->op + ".");
            YYERROR;
          }

        } else if ($1->op == "mdataof") {  // ignore the mdataof
          auto er = cast<AST::Expr>($1->GetR());
          if ((er->op == "elemof") || (er->GetSymbol()))
            $$ = er;
          else {
            Parser::error($1->LOC(), "expect a subscription but got a " + $1->op + ".");
            YYERROR;
          }
        } else if ($1->op != "elemof") {
          Parser::error($1->LOC(), "expect a subscription but got a " + $1->op + ".");
          YYERROR;
        } else
          $$ = $1;
      }
    ;

maybe_paren_as_index
    : %empty {
        if (parsing_derivation_decl) parsing_paren_as_index = true;
      }
    ;

subscript_like_expr /* for multi-dim element accesses and also mdspan derivations */
    : IDENTIFIER LBRAKT maybe_paren_as_index s_expr RBRAKT {
        parsing_paren_as_index = false;
        if (parsing_derivation_decl) {  /* mdspan */
          $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::MultiDimSpans>(@1, $1, $4));
        } else {
          $$ = AST::Make<AST::Expr>(@1, "elemof", AST::Make<AST::Identifier>(@1, $1), $4);
        }
      }
    | IDENTIFIER LBRAKT maybe_paren_as_index s_expr RBRAKT subscriptions {
        parsing_paren_as_index = false;
        if (parsing_derivation_decl)
          Parser::error(@4, "must use 'a[(1), (2), ...]' for mdspan derivations.");

        assert ($6->Count() > 0);
        $6->Insert($4, 0);
        AST::ptr<AST::Expr> expr = nullptr;
        for (auto e : $6->AllValues()) {
          if (expr == nullptr)
            expr = AST::Make<AST::Expr>(@1, "elemof", AST::Make<AST::Identifier>(@1, $1), e);
          else
            expr = AST::Make<AST::Expr>(@1, "elemof", expr, e);
        }
        $$ = expr;
      }
    | IDENTIFIER FNSPAN LBRAKT maybe_paren_as_index s_expr RBRAKT subscriptions {
        parsing_paren_as_index = false;
        Parser::error(@3, "must use 'a.span[(1), (2), ...]' for mdspan derivations.");
        YYERROR;
      }
    | IDENTIFIER LBRAKT maybe_paren_as_index s_expr COMMA value_list RBRAKT {
        parsing_paren_as_index = false;
        if (!parsing_derivation_decl)
          Parser::error(@4, "must use '[a][2]...' for multi-dimensional array access.");
        $6->Insert($4, 0);
        $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::MultiDimSpans>(@1, $1, $6));
      }
    | IDENTIFIER FNSPAN LBRAKT maybe_paren_as_index s_expr COMMA value_list RBRAKT {
        parsing_paren_as_index = false;
        if (!parsing_derivation_decl)
          Parser::error(@3, "must use '[a][2]...' for multi-dimensional array access.");
        $7->Insert($5, 0);
        $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::MultiDimSpans>(@1, $1, $7));
      }
/*
    | IDENTIFIER LBRACE s_expr RBRACE {
        if (!parsing_derivation_decl)
          Parser::error(@3, "must use 'a{(1)}' for ituple derivations.");
        $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::MultiDimSpans>(@1, $1, $3));
      }
*/

ituple_derivation
    : IDENTIFIER LBRACE { parsing_paren_as_index = true; } g_value_list RBRACE {
        parsing_paren_as_index = false;
        $4->SetDelimiter(", ");
        $$ = AST::Make<AST::Expr>(@1, AST::Make<AST::IntTuple>(@1, $1, $4));
      }
    ;

ids_list
    : ids_list COMMA ids_expr {
        $1->Append($3);
        $$ = $1;
      }
    | ids_expr {
        $$ = AST::Make<AST::MultiValues>(@1, ", ");
        $$->Append($1);
      }
    ;

wait_stmt
    : WAIT ids_list { $$ = AST::Make<AST::Wait>(@1, $2); }
    ;

trigger_stmt
    : TRIGGER ids_list { $$ = AST::Make<AST::Trigger>(@1, $2); }
    | TRIGGER ids_list CHAIN ids_list {
        $$ = AST::Make<AST::Trigger>(@1, $2, $4);
      }
    | TRIGGER DOT PBLEVEL ids_list {
        if ($3 != ParallelLevel::CLUSTER) {
          error(@3, "only 'cluster' scope is supported for trigger.");
          YYERROR;
        }
        $$ = AST::Make<AST::Trigger>(@1, $4, nullptr, true);
      }
    | TRIGGER DOT PBLEVEL ids_list CHAIN ids_list {
        if ($3 != ParallelLevel::CLUSTER) {
          error(@3, "only 'cluster' scope is supported for trigger.");
          YYERROR;
        }
        $$ = AST::Make<AST::Trigger>(@1, $4, $6, true);
      }
    ;

align_func
    : ALIGNUP { $$ = $1; }
    | ALIGNDOWN { $$ = $1; }
    ;

builtin_print_func
    : PRINT   { $$ = $1; }
    | PRINTLN { $$ = $1; }
    ;

arith_builtin_func
    : ACOS     { $$ = $1; }
    | ASIN     { $$ = $1; }
    | ATAN     { $$ = $1; }
    | ATAN2    { $$ = $1; }
    | CEIL     { $$ = $1; }
    | COS      { $$ = $1; }
    | COSH     { $$ = $1; }
    | EXP      { $$ = $1; }
    | EXP2F    { $$ = $1; }
    | EXPM1    { $$ = $1; }
    | FABS     { $$ = $1; }
    | FMAF     { $$ = $1; }
    | FRCP_RN  { $$ = $1; }
    | FLOOR    { $$ = $1; }
    | GELU     { $$ = $1; }
    | ISFINITE { $$ = $1; }
    | FMAX     { $$ = $1; }
    | FMIN     { $$ = $1; }
    | ROUND    { $$ = $1; }
    | RSQRT    { $$ = $1; }
    | SIGMOID  { $$ = $1; }
    | SIN      { $$ = $1; }
    | SINH     { $$ = $1; }
    | SOFTPLUS { $$ = $1; }
    | SQRT     { $$ = $1; }
    | TAN      { $$ = $1; }
    | TANH     { $$ = $1; }
    | LOG1P    { $$ = $1; }
    | LOG      { $$ = $1; }
    | POW      { $$ = $1; }
    | SIGN     { $$ = $1; }
    ;

atomic_builtin_func
    : ATOMIC_ADD  { $$ = $1; }
    | ATOMIC_SUB  { $$ = $1; }
    | ATOMIC_EXCH { $$ = $1; }
    | ATOMIC_MIN  { $$ = $1; }
    | ATOMIC_MAX  { $$ = $1; }
    | ATOMIC_AND  { $$ = $1; }
    | ATOMIC_OR   { $$ = $1; }
    | ATOMIC_XOR  { $$ = $1; }
    | ATOMIC_CAS  { $$ = $1; }
    ;

suffix_exprs
    : suffix_exprs COMMA suffix_expr {
        $1->Append($3);
        $$ = $1;
      }
    | suffix_expr {
        $$ = AST::Make<AST::MultiValues>(@1, ", ");
        $$->Append($1);
      }
    ;

suffix_expr
    : VECTORIZE LPAREN IDENTIFIER COMMA s_expr RPAREN {
        auto mv = AST::Make<AST::MultiValues>(@1, ", ");
        mv->Append(AST::Make<AST::Expr>(@1, AST::Make<AST::Identifier>(@3, $3)));
        mv->Append($5);
        $$ = AST::Make<AST::AttributeExpr>(@1, $1, mv);
    }
    | UNROLL LPAREN NUM RPAREN {
        if ($3 <= 0) {
          error(@3, "unroll factor must be a positive integer");
          YYABORT;
        }
        auto mv = AST::Make<AST::MultiValues>(@1, ", ");
        mv->Append(AST::Make<AST::Expr>(@1, AST::Make<AST::IntLiteral>(@3, $3)));
        $$ = AST::Make<AST::AttributeExpr>(@1, $1, mv);
    }
    | UNROLL {
        auto mv = AST::Make<AST::MultiValues>(@1, ", ");
        $$ = AST::Make<AST::AttributeExpr>(@1, $1, mv);
    }
  ;

call_expr
    : arith_builtin_func LPAREN s_expr RPAREN {
        auto args = AST::Make<AST::MultiValues>(@3);
        args->Append($3);
        $$ = AST::Make<AST::Expr>(@1,
             AST::Make<AST::Call>(@1,
             AST::Make<AST::Identifier>(@1, $1), args, AST::Call::BIF | AST::Call::ARITH | AST::Call::EXPR));
      }
    | arith_builtin_func LPAREN s_expr COMMA s_expr RPAREN {
        auto args = AST::Make<AST::MultiValues>(@3);
        args->Append($3);
        args->Append($5);
        $$ = AST::Make<AST::Expr>(@1,
             AST::Make<AST::Call>(@1,
             AST::Make<AST::Identifier>(@1, $1), args, AST::Call::BIF | AST::Call::ARITH | AST::Call::EXPR));
      }
    | arith_builtin_func LPAREN s_expr COMMA s_expr COMMA s_expr RPAREN {
        auto args = AST::Make<AST::MultiValues>(@3);
        args->Append($3);
        args->Append($5);
        args->Append($7);
        $$ = AST::Make<AST::Expr>(@1,
             AST::Make<AST::Call>(@1,
             AST::Make<AST::Identifier>(@1, $1), args, AST::Call::BIF | AST::Call::ARITH | AST::Call::EXPR));
      }
    | align_func LPAREN s_expr COMMA s_expr RPAREN {
        auto mn = AST::Make<AST::MultiValues>(@1, ", ");
        mn->Append($3);
        mn->Append($5);
        $$ = AST::Make<AST::Expr>(@1,
             AST::Make<AST::Call>(@1,
             AST::Make<AST::Identifier>(@1, $1), mn, AST::Call::BIF | AST::Call::EXPR));
      }
    | TOCAST LT fundamental_type GT LPAREN s_expr RPAREN {
        auto ce = AST::Make<AST::CastExpr>(@1, $6);
        ce->SetTo($3);
        ce->SetExplicit(true);
        $$ = ce;
      }
    | TOCAST LT cstrings GT LPAREN s_expr RPAREN {
        auto ce = AST::Make<AST::CastExpr>(@1, $6);
        ce->SetForeignType($3);
        ce->SetExplicit(true);
        $$ = ce;
      }
    | TOCAST LT cstrings GT LPAREN NULLPTR RPAREN {
        auto np = AST::Make<AST::Expr>(@6, AST::Make<AST::Nullptr>(@6));
        auto ce = AST::Make<AST::CastExpr>(@1, np);
        ce->SetForeignType($3);
        ce->SetExplicit(true);
        $$ = ce;
      }
    | MAX_PARALLEL_BY LT PBLEVEL GT LPAREN RPAREN {
        // `__max_parallel_by<level>()` is a compiler built-in. Early semantic
        // analysis validates it and qualifies the name with the runtime
        // namespace (`croq::`), so the parser stays target-agnostic here.
        auto args = AST::Make<AST::MultiValues>(@1);
        auto name = MaxParallelByFunc($3);
        auto call = AST::Make<AST::Call>(
            @1, AST::Make<AST::Identifier>(@1, name), args,
            AST::Call::BIF | AST::Call::EXPR);
        call->SetType(MakeIntegerType(/*m=*/true));
        $$ = AST::Make<AST::Expr>(@1, call);
      }
    ;

cstrings /* concatenate strings */
    : cstrings STRING { $$ = $1 + $2; }
    | STRING { $$ = $1; }
    ;

id_with_namespace
    : id_with_namespace DCOLS IDENTIFIER { $$ = $1 + "::" + $3; }
    | id_with_namespace DCOLS INTRINSIC_IDENTIFIER { $$ = $1 + "::" + $3; }
    | IDENTIFIER { $$ = $1; }
    | INTRINSIC_IDENTIFIER { $$ = $1; }
    ;

intrinsic_id
    : intrinsic_id DCOLS IDENTIFIER { $$ = $1 + "::" + $3; }
    | intrinsic_id DCOLS INTRINSIC_IDENTIFIER { $$ = $1 + "::" + $3; }
    | INTRINSIC_IDENTIFIER { $$ = $1; }
    ;

inlcpp_stmt
    : INLCPP LPAREN cstrings RPAREN {
        $$ = AST::Make<AST::CppSourceCode>(@3, $3, AST::CppSourceCode::Inline);
      }

call_stmt
    : CALL id_with_namespace LPAREN device_passables RPAREN {
        $$ = AST::Make<AST::Call>(@1,
                AST::Make<AST::Identifier>(@2, $2), $4);
      }
    | CALL id_with_namespace template_params LPAREN device_passables RPAREN {
        $$ = AST::Make<AST::Call>(@1,
                AST::Make<AST::Identifier>(@2, $2), $5, $3);
      }
    | FILL LPAREN s_expr COMMA s_expr RPAREN {
        auto args = AST::Make<AST::MultiValues>(@1, ", ");
        args->Append($3);
        args->Append($5);
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, "fill"),
                                  args, AST::Call::BIF | AST::Call::FILL);
      }
    | FILL LPAREN subdata_expr COMMA s_expr RPAREN {
        auto args = AST::Make<AST::MultiValues>(@1, ", ");
        args->Append(AST::Make<AST::Expr>(@3, $3));
        args->Append($5);
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, "fill"),
                                  args, AST::Call::BIF | AST::Call::FILL);
      }
    | ASSERT LPAREN s_expr COMMA cstrings RPAREN {
        auto mv = AST::Make<AST::MultiValues>(@1, ", ");
        mv->Append($3);
        mv->Append(AST::Make<AST::StringLiteral>(@5, $5));
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), mv, AST::Call::BIF);
      }
    | builtin_print_func LPAREN value_list RPAREN {
        $3->SetDelimiter(", ");
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), $3, AST::Call::BIF);
      }
    | builtin_print_func NOT LPAREN value_list RPAREN {
        $4->SetDelimiter(", ");
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), $4,
                                  AST::Call::BIF | AST::Call::COMPTIME);
      }
    | LIB_CALL LPAREN value_list RPAREN {
        $3->SetDelimiter(", ");
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), $3,
                                  AST::Call::BIF | AST::Call::LIBCALL);
      }
    | atomic_builtin_func LPAREN value_list RPAREN {
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), $3,
                                  AST::Call::BIF | AST::Call::ATOMIC);
      }
    | BAR_ARRIVE LPAREN value_list RPAREN {
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), $3,
                                  AST::Call::BIF);
      }
    | BAR_SYNC LPAREN value_list RPAREN {
        $$ = AST::Make<AST::Call>(@1, AST::Make<AST::Identifier>(@1, $1), $3,
                                  AST::Call::BIF);
      }
    // Intrinsic passthrough calls. The `SetExpr` flag is applied by the
    // enclosing `assignment` production when the call is used as an
    // expression (e.g. `y = some_intrinsic(x, z)`), but must not be set here
    // or statement-position intrinsic calls (e.g. `mylib::fence();`)
    // are skipped by code generation.
    | intrinsic_id LPAREN device_passables RPAREN {
        auto call = AST::Make<AST::Call>(@1,
            AST::Make<AST::Identifier>(@1, $1), $3);
        call->SetIntrinsic();
        $$ = call;
      }
    | intrinsic_id template_params LPAREN device_passables RPAREN {
        auto call = AST::Make<AST::Call>(@1,
            AST::Make<AST::Identifier>(@1, $1), $4, $2);
        call->SetIntrinsic();
        $$ = call;
      }
    ;


swap_stmt
    : SWAP LPAREN id_list RPAREN {
        if ($3->Count() != 2)
          Parser::error(@3, "Builtin function 'swap' accept exact two parameters.");
        $$ = AST::Make<AST::Rotate>(@1, $3);
      }
    | SWAP id_list {
        if ($2->Count() != 2)
          Parser::error(@2, "Builtin function 'swap' accept exact two parameters.");
        $$ = AST::Make<AST::Rotate>(@1, $2);
      }
    | ROTATE LPAREN id_list RPAREN {
        if ($3->Count() < 2)
          Parser::error(@3, "Builtin function 'rotate' accept two or more parameters.");
        $$ = AST::Make<AST::Rotate>(@1, $3);
      }
    | ROTATE id_list {
        if ($2->Count() < 2)
          Parser::error(@2, "Builtin function 'rotate' accept two or more parameters.");
        $$ = AST::Make<AST::Rotate>(@1, $2);
      }
    ;

break_stmt : BREAK { $$ = AST::Make<AST::Break>(@1); }

continue_stmt : CONTINUE { $$ = AST::Make<AST::Continue>(@1); }

yield_stmt : YIELD { $$ = AST::Make<AST::Yield>(@1); }

// Extended asm: __asm__ [volatile] ( template [: outputs [: inputs [: clobbers ]]] )
asm_stmt
  : ASM asm_volatile_opt LPAREN STRING RPAREN {
      auto s = AST::Make<AST::AsmStmt>(@$);
      s->isVolatile = $2;
      s->templateStr = $4;
      $$ = s;
    }
  | ASM asm_volatile_opt LPAREN STRING COL asm_op_list RPAREN {
      auto s = AST::Make<AST::AsmStmt>(@$);
      s->isVolatile = $2;
      s->templateStr = $4;
      s->outputOperands = $6;
      $$ = s;
    }
  | ASM asm_volatile_opt LPAREN STRING COL asm_op_list COL asm_op_list RPAREN {
      auto s = AST::Make<AST::AsmStmt>(@$);
      s->isVolatile = $2;
      s->templateStr = $4;
      s->outputOperands = $6;
      s->inputOperands = $8;
      $$ = s;
    }
  | ASM asm_volatile_opt LPAREN STRING COL asm_op_list COL asm_op_list COL asm_clobber_list RPAREN {
      auto s = AST::Make<AST::AsmStmt>(@$);
      s->isVolatile = $2;
      s->templateStr = $4;
      s->outputOperands = $6;
      s->inputOperands = $8;
      s->clobbers = $10;
      $$ = s;
    }
  | ASM ASM_GOTO {
      Parser::error(@1, "__asm__ goto is not supported.");
      YYERROR;
    }
  | ASM error {
      Parser::error(@1, "invalid __asm__ syntax.");
      YYERROR;
    }
  ;

asm_volatile_opt
  : ASM_VOLATILE { $$ = true; }
  | %empty       { $$ = false; }
  ;

asm_op_list
  : asm_op                         { $$ = {$1}; }
  | asm_op_list COMMA asm_op       { $$ = $1; $$.push_back($3); }
  | %empty                         { $$ = {}; }
  ;

asm_op
  : STRING LPAREN g_expr RPAREN {
      auto op = AST::Make<AST::AsmOperand>(@$);
      op->constraint = $1;
      op->expression = dyn_cast<AST::Expr>($3);
      $$ = op;
    }
  | LBRAKT IDENTIFIER RBRAKT STRING LPAREN g_expr RPAREN {
      auto op = AST::Make<AST::AsmOperand>(@$);
      op->symbolicName = $2;
      op->constraint = $4;
      op->expression = dyn_cast<AST::Expr>($6);
      $$ = op;
    }
  ;

asm_clobber_list
  : STRING                           { $$ = {$1}; }
  | asm_clobber_list COMMA STRING    { $$ = $1; $$.push_back($3); }
  | %empty                           { $$ = {}; }
  ;

%%

std::pair<ptr<AST::Identifier>, ptr<AST::MultiValues>>
ElementMultiValues(const ptr<AST::Expr>&e) {
  auto mv = AST::Make<AST::MultiValues>(e->LOC());
  ptr<AST::Identifier> id = nullptr;
  if (e->IsReference()) {
    id = cast<AST::Identifier>(e->GetR());
  } else {
    auto we = e;
    while (true) {
      if (we->op != "elemof")
        choreo_unreachable("unable to handle this expr: " + PSTR(we));
      mv->Insert(we->GetR(), 0);
      if (id = dyn_cast<AST::Identifier>(we->GetL()))
        break;
      else
        we = cast<AST::Expr>(we->GetL());
    }
  }
  return std::make_pair(id, mv);
}

inline const ptr<AST::MultiValues> DeSugerDimensions(const ptr<AST::MultiValues>& mv, bool notile, bool ret_null) {
  if (mv == nullptr) return nullptr;

  bool all_notile = true;;
  for (auto v : mv->AllValues()) {
    if (auto id = AST::GetIdentifier(*v); id && (id->name == "_")) {
      if (notile)
        id->name = "__choreo_no_tiling__";
      else
        id->name = "__choreo_parent_dim__";
    } else
      all_notile = false;
  }

  if (all_notile && ret_null) return nullptr;

  mv->SetDelimiter(", ");

  return mv;
}

inline const ptr<AST::MultiValues> UBoundAll(const ptr<AST::MultiValues>& mv, bool notile_only) {
  if (mv == nullptr) return nullptr;

  auto res = AST::Make<AST::MultiValues>(mv->LOC());

  for (auto v : mv->AllValues()) {
    if (auto id = AST::GetIdentifier(*v); id && (id->name == "__choreo_no_tiling__"))
      res->Append(AST::MakeIntExpr(id->LOC(), 1));
    else {
      if (notile_only)
        res->Append(v);
      else
        res->Append(AST::Make<AST::Expr>(v->LOC(), "ubound", v->Clone()));
    }
  }
  res->SetDelimiter(", ");

  return res;
}

// Bison expects us to provide implementation - otherwise linker complains
void Parser::error(const location &loc , const std::string &message) {
  RecordStaticCheckError(loc.begin.get_filename(), loc.begin.get_line(),
                        loc.begin.get_column(), message);
  errs() << loc << ": ";
  errs() << ((should_use_colors()) ? color_red : "") << "error: "
         << ((should_use_colors()) ? color_reset : "");
  errs() << message << "\n";

  if (CCtx().ShowSourceLocation()) {
    std::string error_line = CCtx().GetSourceLine(loc.begin.line);
    if (!error_line.empty()) {
      errs() << "  " << error_line << "\n";

      int col = CCtx().MapExpandedColToOriginal(loc.begin.line,
                                                loc.begin.column);
      errs() << "  ";
      for (int i = 1; i < col; ++i) errs() << " ";
      errs() << "^" << "\n";
    }
  }

  if (auto* instance = FindActiveChoreoTemplateInstance(
          loc.begin.filename, static_cast<size_t>(loc.begin.line))) {
    Choreo::info(location(instance->filename,
                          static_cast<int>(instance->request_line),
                          static_cast<int>(instance->request_column)),
                 "in instantiation of Choreo template '" +
                     instance->display_name + "' requested here");
  }

  pctx.recordError();
}

void Choreo::info(const location &loc , const std::string &message) {
  if (CCtx().InhibitWarning()) return;
  errs() << loc << ": ";
  errs() << ((should_use_colors()) ? color_blue: "") << "info: "
         << ((should_use_colors()) ? color_reset : "");
  errs() << message << "\n";

  if (!CCtx().ShowSourceLocation()) return;

  std::string error_line = CCtx().GetSourceLine(loc.begin.line);
  if (!error_line.empty()) {
    errs() << "  " << error_line << "\n";

    int col = CCtx().MapExpandedColToOriginal(loc.begin.line, loc.begin.column);
    errs() << "  ";
    for (int i = 1; i < col; ++i) errs() << " ";
    errs() << "^" << "\n";
  }
}
