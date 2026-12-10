#ifndef __CHOREO_PRE_PROCESS_HPP__
#define __CHOREO_PRE_PROCESS_HPP__

#include <iostream>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <unordered_map>
#include <vector>

namespace Choreo {

struct MacroSub {
  int orig_col; // 1-based column of macro name in original line
  int orig_len; // length of macro name
  int repl_len; // length of replacement text
};

struct Bundle {
  size_t start;
  size_t end;
};

struct Range {
  size_t start{}, end{};
};

class Preprocess {
public:
  Preprocess(std::ostream& o);
  using DefineMap = std::unordered_map<std::string, std::string>;
  using FuncMap =
      std::unordered_map<std::string, std::tuple<std::string, std::string>>;

protected:
  std::ostream& final_output;
  std::ostringstream template_input;
  std::ostream& output;
  DefineMap globalDefines;
  DefineMap localDefines;
  FuncMap globalDefinedFuncs;
  FuncMap localDefinedFuncs;

  int choreo_brace_count = 0;
  int kernel_brace_count = 0;

  int uc_if_count = 0;
  int co_if_count = 0;

  bool co_skip_line = false;
  bool uc_skip_line = false;

  std::stack<bool> co_condition_stack;
  std::stack<bool> co_skip_stack;

  std::stack<bool> uc_condition_stack;
  std::stack<bool> uc_skip_stack;

  enum CodePartition {
    CP_CHOREO,
    CP_KERNEL,
    CP_USER,
  };

  CodePartition code_partition = CP_USER;

  bool c_skip = false;
  size_t line_num = 1;

  bool has_cok = false;

  std::string cc_file;
  std::string pp_file;
  std::vector<std::string> include_lines;
  std::vector<std::string> cok_codes;

  std::string build_path;

  bool debug = false;

protected:
  const std::string SubStituteMacroFuncs(const std::string& line,
                                         const FuncMap& funcs, bool& changed);

  const std::string SubStituteDefines(const std::string& line,
                                      const DefineMap& defines,
                                      const FuncMap& funcs,
                                      std::vector<MacroSub>* subs = nullptr);
  const std::string SubstituteGlobalDefines(const std::string& line);
  const std::string
  SubstituteLocalDefines(const std::string& line,
                         std::vector<MacroSub>* subs = nullptr);
  const std::string SubstituteGlobalMacroFuncs(const std::string& line,
                                               bool& changed);
  const std::string SubstituteLocalMacroFuncs(const std::string& line,
                                              bool& changed);
  bool isDirective(const std::string& line, const std::string& directive,
                   bool blank = true);
  const std::string
  preprocessBooleanExpression(const std::string& expr, const DefineMap& defines,
                              std::unordered_map<std::string, bool>& macroMap);
  bool EvaluateBooleanExpression(const std::string& condition_expr,
                                 const DefineMap& defines);
  bool EvaluateIfExpression(const std::string& raw_expr,
                            const DefineMap& defines, const FuncMap& funcs);
  const std::string HandleCComments(const std::string& line);
  void HandleOneUserLine(const std::string& line);
  void HandleOneKernelLine(const std::string& line, bool handle_comment = true);
  void HandleOneChoreoLine(const std::string& line, bool handle_comment = true);
  bool IsPragmaCroqIntrinsic(const std::string& line) const;
  // `#pragma croq dma_diagnosis` (alias: choreo). Handled here rather than in
  // the parser because the flag has to be set before the target pipeline is
  // planned, and because the line must not reach the host compiler.
  bool IsPragmaDmaDiagnosis(const std::string& line) const;
  std::string TransformPragmaCroqIntrinsic(const std::string& line,
                                           bool register_global = true);

  /// Track intrinsic prefixes seen so far for duplicate detection.
  std::set<std::string> seen_intrinsic_prefixes;

public:
  virtual bool ExtractDeviceKernel(std::ostream& cok_ss);
  virtual bool Process(std::istream& input);
}; // class Preprocess

} // end namespace Choreo

#endif //__CHOREO_PRE_PROCESS_HPP__
